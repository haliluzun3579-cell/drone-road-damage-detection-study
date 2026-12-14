#!/usr/bin/env python3
"""Build a local COCO dataset from two selected road-damage sources with different views.

A third low-altitude UAV mask source is audited but excluded.

This script only prepares and audits data. It never starts model training.
The output is published only after every source and split passes validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import textwrap
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("crack", "pothole", "repair_patch")
CAT_ID = {name: index + 1 for index, name in enumerate(CLASSES)}
CATEGORIES = [
    {"id": 1, "name": "crack", "supercategory": "road_damage"},
    {"id": 2, "name": "pothole", "supercategory": "road_damage"},
    {"id": 3, "name": "repair_patch", "supercategory": "road_surface"},
]
SOURCE_INFO = {
    "kaggle_ground": {
        "title": "Road Damage Dataset: Potholes, Cracks and Manholes",
        "url": "https://zenodo.org/records/18528034",
        "license": "CC BY 4.0",
        "view": "vehicle-mounted forward view; 10-15 degrees to road plane",
        "height": "1.2-1.5 m",
    },
    "rdv_drone": {
        "title": "RoadDamageVision v3",
        "url": "https://data.mendeley.com/datasets/ypm4h4z25c/3",
        "license": "CC BY 4.0",
        "view": "drone aerial; camera angle and altitude not specified",
        "height": "",
    },
    "uav_low": {
        "title": "Multi-Source Pavement Crack Segmentation Dataset, UAV 3/6/10 m subset",
        "url": "https://zenodo.org/records/22697998",
        "license": "CC BY 4.0",
        "view": "low-altitude UAV; source height retained per image",
        "height": "3, 6, or 10 m",
    },
}
MAX_SOURCE_BOX_CLIP_PX = 12.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaggle-archive", type=Path, default=ROOT / "data/raw_camera_angle_rebuild/kaggle_zenodo_18528034/data.zip")
    p.add_argument("--rdv-archive", type=Path, default=ROOT / "data/raw_camera_angle_rebuild/roaddamagevision_mendeley_v3/china_spain_uav.v2i.coco.zip")
    p.add_argument("--output", type=Path, default=ROOT / "data/camera_angle_merged_v1")
    return p.parse_args()


def blank_coco(description: str) -> dict[str, Any]:
    return {
        "info": {"description": description, "year": 2026},
        "licenses": [
            {"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
        ],
        "images": [], "annotations": [], "categories": CATEGORIES,
    }


def zip_member(zf: zipfile.ZipFile, candidates: list[str]) -> str:
    members = set(zf.namelist())
    for candidate in candidates:
        if candidate in members:
            return candidate
    basename = Path(candidates[-1]).name
    matches = [name for name in members if Path(name).name == basename]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Cannot uniquely locate archive member {basename}: {matches[:5]}")


def verify_image(raw: bytes, source_name: str, expected: tuple[int, int] | None = None) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw)) as im:
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        size = im.size
    if expected and size != expected:
        raise ValueError(f"Image dimensions disagree for {source_name}: actual={size}, annotation={expected}")
    if size[0] < 2 or size[1] < 2:
        raise ValueError(f"Invalid image dimensions for {source_name}: {size}")
    return size


def checked_box(box: Any, width: int, height: int, context: str) -> tuple[list[float], float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"Malformed bbox for {context}: {box}")
    x, y, bw, bh = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x, y, bw, bh)) or bw <= 0 or bh <= 0:
        raise ValueError(f"Non-finite or zero-area bbox for {context}: {box}")
    excursion = max(0.0, -x, -y, x + bw - width, y + bh - height)
    if excursion > MAX_SOURCE_BOX_CLIP_PX:
        raise ValueError(f"Out-of-image bbox for {context}: {box}, image={width}x{height}")
    # Some source polygon-to-COCO conversions extend a few pixels beyond image edges.
    # Clip only the visible intersection; the audit report records every affected box.
    x2, y2 = x + bw, y + bh
    x = min(max(x, 0.0), float(width))
    y = min(max(y, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    bw, bh = x2 - x, y2 - y
    if bw <= 0 or bh <= 0:
        raise ValueError(f"BBox vanished while clipping for {context}: {box}")
    return [round(x, 4), round(y, 4), round(bw, 4), round(bh, 4)], excursion


def source_group_rdv(filename: str) -> str:
    stem = Path(filename).stem
    match = re.match(r"^(.*?_\d+)_jpg\.rf\.[0-9a-f]+$", stem, flags=re.IGNORECASE)
    return match.group(1) if match else stem


def kaggle_group(filename: str) -> str:
    stem = Path(filename).stem
    match = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", stem)
    if not match:
        return "capture_date_unknown"
    y, m, d = match.groups()
    return f"capture_date_{y}-{m}-{d}"


def kaggle_split(group: str) -> str:
    # Hold out complete capture dates so adjacent video frames cannot cross splits.
    if group == "capture_date_2025-03-16":
        return "val"
    if group == "capture_date_2025-02-26":
        return "test"
    return "train"


class Builder:
    def __init__(self, stage: Path):
        self.stage = stage
        self.data = {s: blank_coco(f"Camera-angle road damage dataset, {s} split") for s in ("train", "val", "test")}
        self.next_image_id = 1
        self.next_annotation_id = 1
        self.manifest: list[dict[str, Any]] = []
        self.source_counts: Counter[str] = Counter()
        self.class_counts: Counter[str] = Counter()
        self.kaggle_group_counts: Counter[str] = Counter()
        self.hashes: dict[str, tuple[str, str, str]] = {}
        self.clipped_boxes = 0
        self.max_clipping_px = 0.0
        self.preview_candidates: list[tuple[str, str, str]] = []

    def add_image(self, *, split: str, source: str, source_name: str, raw: bytes,
                  expected: tuple[int, int] | None, group: str, source_split: str,
                  view: str, height_m: str, annotation_method: str,
                  source_categories: str, projected_classes: str) -> int:
        if split not in self.data:
            raise ValueError(f"Unknown split {split}")
        info = SOURCE_INFO[source]
        size = verify_image(raw, source_name, expected)
        sha = hashlib.sha256(raw).hexdigest()
        old = self.hashes.get(sha)
        if old:
            raise ValueError(f"Exact duplicate image would be counted twice: {source_name}; first={old}")
        self.hashes[sha] = (source, split, source_name)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(source_name).name)
        filename = f"images/{split}/{source}_{safe}"
        target = self.stage / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        image_id = self.next_image_id
        self.next_image_id += 1
        self.data[split]["images"].append({
            "id": image_id, "file_name": filename, "width": size[0], "height": size[1],
            "source": source, "source_dataset": info["title"], "source_url": info["url"],
            "source_image_name": source_name, "source_group": group,
            "camera_view": view or info["view"], "flight_height_m": height_m or info["height"],
            "source_split": source_split, "source_license": info["license"], "license": 1,
            "annotation_method": annotation_method,
            "source_categories": source_categories, "project_classes": projected_classes,
            "sha256": sha,
        })
        self.source_counts[f"{split}.{source}.images"] += 1
        self.manifest.append({
            "split": split, "source": source, "source_dataset": info["title"],
            "source_file": source_name, "output_file": filename, "source_group": group,
            "camera_view": view or info["view"], "flight_height_m": height_m or info["height"],
            "source_split": source_split, "source_categories": source_categories,
            "project_classes": projected_classes, "annotation_method": annotation_method,
            "license": info["license"], "sha256": sha,
        })
        return image_id

    def add_annotation(self, split: str, image_id: int, class_name: str, box: Any,
                       image_size: tuple[int, int], source_class: str, method: str) -> None:
        bbox, clipping_px = checked_box(box, image_size[0], image_size[1], f"{image_id}:{source_class}")
        self.clipped_boxes += int(clipping_px > 0)
        self.max_clipping_px = max(self.max_clipping_px, clipping_px)
        bw, bh = bbox[2], bbox[3]
        self.data[split]["annotations"].append({
            "id": self.next_annotation_id, "image_id": image_id,
            "category_id": CAT_ID[class_name], "bbox": bbox,
            "area": round(bw * bh, 4), "iscrowd": 0,
            "source_category": source_class, "annotation_method": method,
        })
        self.next_annotation_id += 1
        self.class_counts[f"{split}.{class_name}"] += 1


def build_kaggle(builder: Builder, archive: Path) -> None:
    print("[1/3] Reading and validating Kaggle-linked Zenodo images...", flush=True)
    with zipfile.ZipFile(archive) as zf:
        coco_name = zip_member(zf, ["data/annotations_coco.json", "annotations_coco.json"])
        source = json.loads(zf.read(coco_name))
        categories = {int(c["id"]): str(c["name"]).lower() for c in source["categories"]}
        expected_categories = {"pothole", "crack", "manhole"}
        if set(categories.values()) != expected_categories:
            raise ValueError(f"Unexpected Kaggle source categories: {categories}")
        by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in source["annotations"]:
            by_image[int(ann["image_id"])].append(ann)
        # Exact repeated frames carry conflicting box sets in this archive. Drop every
        # member of those tiny duplicate groups instead of duplicating or unioning labels.
        image_hash_groups: dict[str, list[int]] = defaultdict(list)
        for image in source["images"]:
            member = zip_member(zf, [f"data/images/{Path(image['file_name']).name}", str(image["file_name"])])
            image_hash_groups[hashlib.sha256(zf.read(member)).hexdigest()].append(int(image["id"]))
        duplicate_groups = [ids for ids in image_hash_groups.values() if len(ids) > 1]
        duplicate_ids = {image_id for ids in duplicate_groups for image_id in ids}
        builder.source_counts["kaggle.exact_duplicate_groups_removed"] += len(duplicate_groups)
        builder.source_counts["kaggle.exact_duplicate_image_files_removed"] += len(duplicate_ids)
        mapping = {"pothole": "pothole", "crack": "crack"}
        for image in sorted(source["images"], key=lambda item: item["file_name"]):
            source_id = int(image["id"])
            if source_id in duplicate_ids:
                continue
            anns = by_image.get(source_id, [])
            if not anns:
                builder.source_counts["kaggle.dropped_unannotated_images"] += 1
                continue
            target_anns = [a for a in anns if categories[int(a["category_id"])] in mapping]
            mapped = []
            for ann in target_anns:
                box = ann.get("bbox", [])
                if len(box) != 4 or float(box[2]) <= 0 or float(box[3]) <= 0:
                    builder.source_counts["kaggle.dropped_zero_area_target_boxes"] += 1
                    continue
                mapped.append(ann)
            if target_anns and not mapped:
                builder.source_counts["kaggle.dropped_images_with_only_invalid_target_boxes"] += 1
                continue
            group = kaggle_group(image["file_name"])
            split = kaggle_split(group)
            builder.kaggle_group_counts[f"{split}.{group}"] += 1
            member = zip_member(zf, [f"data/images/{Path(image['file_name']).name}", str(image["file_name"])])
            raw = zf.read(member)
            size = (int(image["width"]), int(image["height"]))
            manhole_only = not mapped
            labels = sorted({categories[int(a["category_id"])] for a in anns})
            target_labels = sorted({mapping[categories[int(a["category_id"])]] for a in mapped})
            image_id = builder.add_image(
                split=split, source="kaggle_ground", source_name=Path(image["file_name"]).name,
                raw=raw, expected=size, group=group, source_split="capture-date group",
                view="vehicle-mounted forward view; 10-15 degrees to road plane",
                height_m="1.2-1.5 m", annotation_method="source COCO bbox; manhole label omitted",
                source_categories=";".join(labels),
                projected_classes=";".join(target_labels) if target_labels else "background_manhole_only",
            )
            if manhole_only:
                builder.source_counts[f"kaggle_ground.{split}.manhole_only_background_images"] += 1
            for ann in mapped:
                source_class = categories[int(ann["category_id"])]
                builder.add_annotation(split, image_id, mapping[source_class], ann["bbox"], size,
                                       source_class, "source COCO bbox derived from polygon")
    print(f"      complete: {builder.source_counts['train.kaggle_ground.images'] + builder.source_counts['val.kaggle_ground.images'] + builder.source_counts['test.kaggle_ground.images']} images", flush=True)


def build_rdv(builder: Builder, archive: Path) -> None:
    print("[2/3] Reading and validating RoadDamageVision COCO splits...", flush=True)
    category_map = {
        "pothole": "pothole", "d00": "crack", "d10": "crack", "d20": "crack",
        "d40": "pothole", "repair": "repair_patch",
    }
    split_names = {"train": "train", "valid": "val", "test": "test"}
    with zipfile.ZipFile(archive) as zf:
        for source_split, split in split_names.items():
            source = json.loads(zf.read(f"{source_split}/_annotations.coco.json"))
            categories = {int(c["id"]): str(c["name"]).lower() for c in source["categories"]}
            by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for ann in source["annotations"]:
                by_image[int(ann["image_id"])].append(ann)
            for image in sorted(source["images"], key=lambda item: item["file_name"]):
                source_name = Path(image["file_name"]).name
                member = zip_member(zf, [f"{source_split}/{source_name}", str(image["file_name"])])
                raw = zf.read(member)
                size = (int(image["width"]), int(image["height"]))
                anns = by_image.get(int(image["id"]), [])
                source_labels = sorted({categories[int(a["category_id"])] for a in anns})
                unknown = [c for c in source_labels if c not in category_map]
                if unknown:
                    raise ValueError(f"Unmapped RoadDamageVision categories in {source_name}: {unknown}")
                projected = sorted({category_map[c] for c in source_labels})
                group = source_group_rdv(source_name)
                image_id = builder.add_image(
                    split=split, source="rdv_drone", source_name=source_name, raw=raw,
                    expected=size, group=group, source_split=source_split,
                    view="drone aerial; camera angle and altitude not specified", height_m="",
                    annotation_method="source COCO bbox; D00/D10/D20 merged as crack; D40 as pothole",
                    source_categories=";".join(source_labels), projected_classes=";".join(projected),
                )
                for ann in anns:
                    source_class = categories[int(ann["category_id"])]
                    builder.add_annotation(split, image_id, category_map[source_class], ann["bbox"],
                                           size, source_class, "source COCO bbox and documented class merge")
    print(f"      complete: {builder.source_counts['train.rdv_drone.images'] + builder.source_counts['val.rdv_drone.images'] + builder.source_counts['test.rdv_drone.images']} images", flush=True)


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    category_names = {int(c["id"]): c["name"] for c in data["categories"]}
    boxes = Counter(category_names[int(a["category_id"])] for a in data["annotations"])
    sources = Counter(i["source"] for i in data["images"])
    source_classes: dict[str, Counter[str]] = defaultdict(Counter)
    by_id = {int(i["id"]): i for i in data["images"]}
    for image in data["images"]:
        source_classes[image["source"]]["images"] += 1
    for ann in data["annotations"]:
        image = by_id[int(ann["image_id"])]
        source_classes[image["source"]][category_names[int(ann["category_id"])] + "_boxes"] += 1
    annotated_ids = {int(a["image_id"]) for a in data["annotations"]}
    return {
        "images": len(data["images"]), "annotations": len(data["annotations"]),
        "background_images": len(data["images"]) - len(annotated_ids),
        "class_boxes": dict(boxes), "source_images": dict(sources),
        "source_class_counts": {k: dict(v) for k, v in source_classes.items()},
    }


def audit_groups(data: dict[str, Any]) -> dict[str, Any]:
    placements: dict[tuple[str, str], set[str]] = defaultdict(set)
    for split, coco in data.items():
        for image in coco["images"]:
            source, group = image["source"], image.get("source_group", "")
            if group:
                placements[(source, group)].add(split)
    leaks = {f"{source}:{group}": sorted(splits) for (source, group), splits in placements.items() if len(splits) > 1}
    if leaks:
        raise ValueError(f"Source groups cross dataset splits: {list(leaks.items())[:10]}")
    return {"groups_checked": len(placements), "cross_split_group_leaks": 0}


def create_preview(stage: Path, data: dict[str, Any]) -> None:
    wanted = [
        ("kaggle_ground", "crack"), ("kaggle_ground", "pothole"),
        ("kaggle_ground", "background_manhole_only"),
        ("rdv_drone", "crack"), ("rdv_drone", "pothole"),
        ("rdv_drone", "repair_patch"),
    ]
    image_map = {int(i["id"]): i for coco in data.values() for i in coco["images"]}
    annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for coco in data.values():
        for ann in coco["annotations"]:
            annotations[int(ann["image_id"])].append(ann)
    category_names = {int(c["id"]): c["name"] for c in CATEGORIES}
    selected = []
    for source, class_name in wanted:
        candidates = []
        for coco in data.values():
            for image in coco["images"]:
                if image["source"] != source:
                    continue
                if class_name == "background_manhole_only":
                    if not annotations[int(image["id"])] and "manhole" in image["source_categories"]:
                        candidates.append(image)
                elif any(category_names[int(a["category_id"])] == class_name for a in annotations[int(image["id"])]):
                    candidates.append(image)
        if candidates:
            selected.append((class_name, sorted(candidates, key=lambda i: i["source_image_name"])[len(candidates)//2]))
    tile_w, tile_h, header_h = 500, 360, 28
    cols = 2
    rows = (len(selected) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    colors = {"crack": "#00e5ff", "pothole": "#ff3939", "repair_patch": "#dd24ff"}
    for idx, (class_name, image) in enumerate(selected):
        col, row = idx % cols, idx // cols
        x0, y0 = col * tile_w, row * (tile_h + header_h)
        header = textwrap.shorten(
            f"{image['source']} | {class_name} | {image['source_image_name']}",
            width=64, placeholder="...",
        )
        draw.text((x0 + 8, y0 + 5), header, fill="black", font=font)
        path = stage / image["file_name"]
        with Image.open(path) as source_image:
            im = source_image.convert("RGB")
        im.thumbnail((tile_w - 18, tile_h - 18))
        ox, oy = x0 + (tile_w - im.width) // 2, y0 + header_h + (tile_h - im.height) // 2
        canvas.paste(im, (ox, oy))
        sx, sy = im.width / image["width"], im.height / image["height"]
        for ann in annotations[int(image["id"])]:
            label = category_names[int(ann["category_id"])]
            x, y, bw, bh = ann["bbox"]
            box = (ox + x*sx, oy + y*sy, ox + (x+bw)*sx, oy + (y+bh)*sy)
            draw.rectangle(box, outline=colors[label], width=3)
            draw.text((box[0]+2, box[1]+2), label, fill=colors[label], font=font)
    canvas.save(stage / "visual_quality_samples.jpg", quality=92)


def write_outputs(builder: Builder, args: argparse.Namespace, stage: Path) -> dict[str, Any]:
    group_audit = audit_groups(builder.data)
    source_splits: dict[str, dict[str, Any]] = {}
    for split, coco in builder.data.items():
        out = stage / "annotations" / f"instances_{split}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(coco, indent=2), encoding="utf-8")
        groups: dict[str, dict[str, Any]] = defaultdict(lambda: blank_coco("Source-specific split"))
        by_id = {int(i["id"]): i for i in coco["images"]}
        for image in coco["images"]:
            groups[image["source"]]["images"].append(image)
        for ann in coco["annotations"]:
            image = by_id[int(ann["image_id"])]
            groups[image["source"]]["annotations"].append(ann)
        for source, subset in groups.items():
            path = stage / "annotations" / "by_source" / split / f"instances_{source}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(subset, indent=2), encoding="utf-8")
            source_splits[f"{split}.{source}"] = summarize(subset)

    fields = [
        "split", "source", "source_dataset", "source_file", "output_file", "source_group",
        "camera_view", "flight_height_m", "source_split", "source_categories", "project_classes",
        "annotation_method", "license", "sha256",
    ]
    with (stage / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(builder.manifest)

    # Final integrity pass over output paths and COCO geometry.
    for split, coco in builder.data.items():
        by_id = {int(i["id"]): i for i in coco["images"]}
        if len(by_id) != len(coco["images"]):
            raise ValueError(f"Duplicate image IDs in {split}")
        for image in coco["images"]:
            if not (stage / image["file_name"]).is_file():
                raise FileNotFoundError(stage / image["file_name"])
        for ann in coco["annotations"]:
            if int(ann["image_id"]) not in by_id:
                raise ValueError(f"Annotation points to missing image in {split}: {ann['id']}")
            image = by_id[int(ann["image_id"])]
            checked_box(ann["bbox"], int(image["width"]), int(image["height"]), f"final:{ann['id']}")

    summaries = {split: summarize(coco) for split, coco in builder.data.items()}
    report = {
        "dataset": "camera_angle_merged_v1",
        "training_started": False,
        "classes": list(CLASSES),
        "included_sources": {k: SOURCE_INFO[k] for k in ("kaggle_ground", "rdv_drone")},
        "excluded_source_reviews": {
            "uav_low": {
                "title": SOURCE_INFO["uav_low"]["title"],
                "url": SOURCE_INFO["uav_low"]["url"],
                "archive_md5": "57a88a77bd9f9e4baf11fbf4fd77e0de",
                "image_mask_pairs": 494,
                "height_counts": {"3 m": 247, "6 m": 198, "10 m": 49},
                "split_counts": {"train": 352, "val": 77, "test": 65},
                "reviewed_examples": [
                    "UAV_3m__000001", "UAV_6m__000001", "UAV_10m__000001", "UAV_3m__000199",
                    "UAV_3m__000031", "UAV_3m__000082", "UAV_3m__000129",
                    "UAV_6m__000132", "UAV_6m__000166", "UAV_6m__000027",
                    "UAV_10m__000015", "UAV_10m__000039", "UAV_10m__000040",
                ],
                "evidence_files": [
                    "../quality_review/uav_low_random_mask_review.jpg",
                    "../quality_review/uav_3m_000199_mask_audit.jpg",
                ],
                "decision": "Excluded from detector training. Multiple inspected mask overlays follow painted road/parking markings closely, creating a risk of teaching markings as cracks. Include only after manual correction and re-audit.",
            }
        },
        "split_summaries": summaries,
        "source_split_summaries": source_splits,
        "kaggle_capture_groups": dict(sorted(builder.kaggle_group_counts.items())),
        "group_split_audit": group_audit,
        "unique_image_sha256_count": len(builder.hashes),
        "duplicates_found": 0,
        "source_boxes_clipped_to_image": builder.clipped_boxes,
        "maximum_observed_source_box_clip_px": builder.max_clipping_px,
        "maximum_allowed_source_box_excursion_px": MAX_SOURCE_BOX_CLIP_PX,
        "source_action_counts": dict(sorted(builder.source_counts.items())),
        "selection_notes": [
            "The vehicle-camera source is retained as an auxiliary view-domain source; it is not drone-view evidence.",
            "Of 45 raw Kaggle-linked boxes extending beyond image edges, 40 were retained after duplicate-frame removal and clipped to the visible image boundary; maximum excursion was 10 px.",
            "Kaggle/Zenodo manhole annotations are omitted from the three target classes. Manhole-only annotated images are kept as background hard negatives.",
            "Five groups of exact-duplicate Kaggle frames had conflicting annotations; all ten duplicate file copies were removed.",
            "RoadDamageVision official train/valid/test splits are preserved. Its published description and downloaded COCO archive report different annotation totals; archive counts are authoritative for this build and the discrepancy is documented in the project README.",
            "RoadDamageVision does not publish flight altitude or camera angle. Evaluate it separately from the vehicle-camera source; do not treat its score as target-drone performance.",
            "The low-altitude 3/6/10 m UAV masks were excluded after 13 visual spot checks showed multiple masks tracing painted road/parking markings. The source is retained only as an excluded-source audit note, not in train/validation/test.",
            "The selected sources contain no confirmed clean, empty-road camera frames from the target IMX219 setup. This dataset cannot establish target-camera false-positive performance.",
        ],
        "archives": {k: str(getattr(args, k)) for k in ("kaggle_archive", "rdv_archive")},
    }
    (stage / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (stage / "classes.json").write_text(json.dumps(CATEGORIES, indent=2), encoding="utf-8")
    create_preview(stage, builder.data)
    write_dataset_readme(stage, report)
    return report


def write_dataset_readme(stage: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Camera-Angle-Mixed Road-Damage Dataset v1", "",
        "Local COCO detection dataset prepared for the project's three classes: crack, pothole, and repair patch. Data preparation only; training has not been run.", "",
        "## Source-specific split counts", "",
        "| Split / source | Images | Boxes | Crack | Pothole | Repair patch | Background |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, item in sorted(report["source_split_summaries"].items()):
        cc = item["class_boxes"]
        lines.append(f"| {key} | {item['images']} | {item['annotations']} | {cc.get('crack', 0)} | {cc.get('pothole', 0)} | {cc.get('repair_patch', 0)} | {item['background_images']} |")
    lines += [
        "", "## How to interpret the sources", "",
        "- `rdv_drone` contains aerial drone images with bounding boxes. The source does not report flight height or camera angle. Its published train/valid/test partitions are preserved.",
        "- `kaggle_ground` contains vehicle-mounted forward-view images at about 1.2–1.5 m and 10–15 degrees to the road plane. It is included as auxiliary view-domain data. Its date groups are split intact: 2025-03-16 for validation and 2025-02-26 for test; other groups are training. Manhole labels are excluded. Manhole-only images are retained as background hard negatives.",
        "- The 3/6/10 m low-altitude mask source was inspected but excluded: multiple sampled masks followed painted road/parking markings closely. Treating these as cracks would create misleading detector labels. Evidence and sample IDs are in `quality_report.json` and the sibling `data/quality_review` images.",
        "- The raw Kaggle-linked source had five groups of identical frames with conflicting annotations; all ten copies were removed. One zero-area crack box was dropped. Of the raw boxes, 40 retained boxes exceeded an image edge by up to 10 px and were clipped to the visible image.",
        "",
        "For a drone-specific baseline, use `annotations/by_source/{split}/instances_rdv_drone.json`. Treat `kaggle_ground` as optional auxiliary data and compare the model with and without it. Do not report the combined test score as drone performance; the vehicle-view test measures transfer to that vehicle-view source only.",
        "",
        "## Files", "",
        "- `images/{train,val,test}/`: copied source images.",
        "- `annotations/instances_{train,val,test}.json`: combined COCO splits.",
        "- `annotations/by_source/{split}/`: source-specific COCO subsets for per-domain evaluation.",
        "- `manifest.csv`: per-image source, group, view, split, class mapping, annotation method, license, and SHA-256.",
        "- `quality_report.json`: source-specific counts, split/group audit, exclusions, and annotation cleaning decisions.",
        "- `visual_quality_samples.jpg`: representative examples with generated boxes.",
        "",
        "## Upstream sources", "",
        "- [Road Damage Dataset: Potholes, Cracks and Manholes](https://zenodo.org/records/18528034) — CC BY 4.0. Source labels: pothole, crack, manhole; 2,009 images at 640×360.",
        "- [RoadDamageVision v3](https://data.mendeley.com/datasets/ypm4h4z25c/3) — CC BY 4.0. Drone images from China and Spain. The record describes 7,647 instances, while the downloaded COCO archive contains 12,830 annotations across its three splits; archive-level counts are used here pending clarification from the source authors.",
        "- [Multi-Source Pavement Crack Segmentation Dataset](https://zenodo.org/records/22697998) — candidate source, not included in the detector dataset because the inspected masks follow painted markings in multiple samples.",
        "",
        "Cite each upstream dataset and this project in academic work. Follow each upstream license and attribution requirement. This folder is local and excluded from Git; do not redistribute source images without reviewing the applicable terms.",
        "",
    ]
    (stage / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    for path in (args.kaggle_archive, args.rdv_archive):
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    stage = output.with_name(output.name + ".building")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    if stage.exists():
        raise FileExistsError(f"Inspect partial output before retry: {stage}")
    # Open archives now; selected image members are decoded and validated below.
    for archive in (args.kaggle_archive, args.rdv_archive):
        with zipfile.ZipFile(archive):
            pass
    stage.mkdir(parents=True)
    builder = Builder(stage)
    print("Preparing local COCO dataset; no model training will run.", flush=True)
    build_kaggle(builder, args.kaggle_archive)
    build_rdv(builder, args.rdv_archive)
    report = write_outputs(builder, args, stage)
    try:
        stage.replace(output)
    except PermissionError:
        # Some synced Windows folders reject atomic directory replacement. Copy the
        # already-audited build, verify the copy, then remove only our sibling stage.
        if output.exists():
            raise
        shutil.copytree(stage, output)
        source_files = {p.relative_to(stage): p.stat().st_size for p in stage.rglob("*") if p.is_file()}
        copied_files = {p.relative_to(output): p.stat().st_size for p in output.rglob("*") if p.is_file()}
        if source_files != copied_files:
            raise RuntimeError("Copied dataset differs from the audited staging folder; both folders were kept.")
        if stage.parent.resolve() != output.parent.resolve() or stage.name != output.name + ".building":
            raise RuntimeError(f"Refusing to remove unexpected staging path: {stage}")
        shutil.rmtree(stage)
    print(f"Prepared dataset: {output}")
    for split, summary in report["split_summaries"].items():
        print(f"{split}: {summary['images']} images, {summary['annotations']} boxes, sources={summary['source_images']}, classes={summary['class_boxes']}")
    print("No training was started. See README.md and quality_report.json for source-specific limits.")


if __name__ == "__main__":
    main()

