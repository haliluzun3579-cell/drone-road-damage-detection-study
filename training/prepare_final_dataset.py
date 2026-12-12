#!/usr/bin/env python3
"""Build the curated local COCO dataset for the final YOLOX-S-Lite experiment.

Data preparation only; this script never starts training.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("crack", "pothole", "repair_patch")
CAT_ID = {name: i + 1 for i, name in enumerate(CLASSES)}
CATEGORIES = [
    {"id": 1, "name": "crack", "supercategory": "road_damage"},
    {"id": 2, "name": "pothole", "supercategory": "road_damage"},
    {"id": 3, "name": "repair_patch", "supercategory": "road_surface"},
]
LICENSE_ID = {"CC BY-SA 4.0": 1, "CC BY 4.0": 2}
MASK_MIN_NATIVE_PIXELS = 20
MASK_MIN_BOX_AREA_640 = 4.0
MODEL_SIDE = 640


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rdd-coco", type=Path, default=ROOT / "data/rdd2022_coco")
    p.add_argument("--mrrd-archive", type=Path, default=ROOT / "data/raw_public_datasets/mrrd/MRDD.zip")
    p.add_argument("--uav-archive", type=Path, default=ROOT / "data/raw_public_datasets/uav_crack_low_3_10m/03_uav_low_3_10m.zip")
    p.add_argument("--uav-splits", type=Path, default=ROOT / "data/raw_public_datasets/uav_crack_low_3_10m/splits.zip")
    p.add_argument("--ird-coco", type=Path, default=ROOT / "data/merged-road-damage")
    p.add_argument("--output", type=Path, default=ROOT / "data/final_training_dataset_v2")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--mrrd-block-size", type=int, default=100)
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dimensions(source: Path | bytes) -> tuple[int, int]:
    data: Any = io.BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(data) as im:
        im.verify()
    data = io.BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(data) as im:
        return im.size


def copy_bytes(data: bytes, dest: Path) -> tuple[int, int]:
    size = dimensions(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return size


def payload() -> dict[str, Any]:
    return {
        "info": {"description": "Curated drone road-damage dataset; see README.md for lineage and limits."},
        "licenses": [{"id": 1, "name": "CC BY-SA 4.0"}, {"id": 2, "name": "CC BY 4.0"}],
        "images": [],
        "annotations": [],
        "categories": CATEGORIES,
    }


def add_image(
    data: dict[str, Any], image_id: int, filename: str, width: int, height: int,
    source: str, source_name: str, license_name: str, method: str,
    group: str = "", flight_height_m: float | None = None,
) -> None:
    row = {
        "id": image_id, "file_name": filename, "width": width, "height": height,
        "source": source, "source_image_name": source_name,
        "source_license": license_name, "license": LICENSE_ID[license_name],
        "annotation_method": method, "source_group": group,
    }
    if flight_height_m is not None:
        row["flight_height_m"] = flight_height_m
    data["images"].append(row)


def add_box(
    data: dict[str, Any], annotation_id: int, image_id: int, class_name: str,
    box: tuple[float, float, float, float], method: str,
) -> None:
    x, y, w, h = box
    data["annotations"].append({
        "id": annotation_id, "image_id": image_id, "category_id": CAT_ID[class_name],
        "bbox": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)],
        "area": round(w * h, 4), "iscrowd": 0, "annotation_method": method,
    })


def build_rdd(args, stage, data, manifest, counts, image_id, ann_id):
    for part in ("train", "val"):
        source_json = read_json(args.rdd_coco / "annotations" / f"instances_{part}2017.json")
        source_cats = {int(c["id"]): c["name"] for c in source_json["categories"]}
        anns_by_image = defaultdict(list)
        for ann in source_json["annotations"]:
            anns_by_image[int(ann["image_id"])].append(ann)
        for src in sorted(source_json["images"], key=lambda x: x["file_name"]):
            src_name = src["file_name"]
            src_path = args.rdd_coco / f"{part}2017" / src_name
            width, height = dimensions(src_path)
            if (width, height) != (int(src["width"]), int(src["height"])):
                raise ValueError(f"RDD dimensions differ for {src_name}")
            out_name = f"rdd_{Path(src_name).stem.lower()}.jpg"
            shutil.copyfile(src_path, stage / part / out_name)
            add_image(data[part], image_id, out_name, width, height,
                      "RDD2022_China_Drone", src_name, "CC BY-SA 4.0",
                      "source COCO boxes; original split retained", f"rdd_{part}2017")
            image_classes = []
            for ann in anns_by_image.get(int(src["id"]), []):
                cls = source_cats[int(ann["category_id"])]
                if cls not in CAT_ID:
                    raise ValueError(f"Unexpected RDD class {cls}")
                x, y, w, h = map(float, ann["bbox"])
                if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
                    raise ValueError(f"Invalid RDD bbox in {src_name}")
                if x < 0 or y < 0 or x + w > width + 1 or y + h > height + 1:
                    raise ValueError(f"Out-of-bounds RDD bbox in {src_name}: {ann['bbox']}")
                add_box(data[part], ann_id, image_id, cls, (x, y, w, h), "RDD2022_source_bbox")
                counts[f"rdd_{part}_{cls}_boxes"] += 1
                image_classes.append(cls)
                ann_id += 1
            counts[f"rdd_{part}_images"] += 1
            manifest.append({
                "split": part, "source": "RDD2022_China_Drone", "source_file": src_name,
                "output_file": f"{part}/{out_name}", "source_group": f"rdd_{part}2017",
                "pavement": "", "flight_height_m": "",
                "source_classes": ";".join(sorted(set(image_classes))),
                "project_classes": ";".join(sorted(set(image_classes))),
                "annotation_method": "source COCO boxes; original split retained",
                "license": "CC BY-SA 4.0",
            })
            image_id += 1
    return image_id, ann_id


def mrrd_boxes(xml_bytes: bytes):
    root = ET.fromstring(xml_bytes)
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid MRDD XML dimensions")
    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        node = obj.find("bndbox")
        if node is None:
            raise ValueError(f"MRDD annotation has no box: {name}")
        # VOC coordinates are one-based and the maximum is inclusive.
        x1, y1 = float(node.findtext("xmin")) - 1, float(node.findtext("ymin")) - 1
        x2, y2 = float(node.findtext("xmax")), float(node.findtext("ymax"))
        clipped = x1 < 0 or y1 < 0 or x2 > width or y2 > height
        x1, y1 = min(max(x1, 0), width), min(max(y1, 0), height)
        x2, y2 = min(max(x2, 0), width), min(max(y2, 0), height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"MRDD box degenerate after clipping: {name}")
        objects.append((name, (x1, y1, x2 - x1, y2 - y1), clipped))
    return width, height, objects


def split_mrrd_groups(records, seed: int):
    groups_by_surface = defaultdict(set)
    for row in records:
        groups_by_surface[row["surface"]].add(row["group"])
    result = {}
    for surface, groups_set in sorted(groups_by_surface.items()):
        groups = sorted(groups_set)
        rng = random.Random(seed + sum(surface.encode("utf-8")))
        rng.shuffle(groups)
        n_train = max(1, round(0.70 * len(groups)))
        n_val = max(1, round(0.15 * len(groups)))
        if n_train + n_val >= len(groups):
            n_train, n_val = max(1, len(groups) - 2), 1
        for group in groups[:n_train]:
            result[group] = "train"
        for group in groups[n_train:n_train + n_val]:
            result[group] = "val"
        for group in groups[n_train + n_val:]:
            result[group] = "test"
    return result


def build_mrrd(args, stage, data, manifest, counts, image_id, ann_id):
    chosen_surfaces = {
        "Drone_Asphalt pavement": "asphalt",
        "Drone_Concrete pavement": "concrete",
    }
    records = []
    with zipfile.ZipFile(args.mrrd_archive) as zf:
        members = set(zf.namelist())
        for folder, surface in chosen_surfaces.items():
            prefix = f"MRDD/MRDD_VOC/{folder}/Annotations/XML files/"
            for xml_name in zf.namelist():
                if not (xml_name.startswith(prefix) and xml_name.lower().endswith(".xml")):
                    continue
                w, h, objects = mrrd_boxes(zf.read(xml_name))
                class_set = {o[0] for o in objects}
                if not objects:
                    counts["mrrd_empty_source_images"] += 1
                    continue
                if not class_set <= {"Crack", "Repair"}:
                    counts["mrrd_images_excluded_for_non_target_or_quarantined_classes"] += 1
                    for class_name in class_set - {"Crack", "Repair"}:
                        counts[f"mrrd_excluded_image_class_{class_name}"] += 1
                    continue
                stem = Path(xml_name).stem
                match = re.search(r"_(\d+)$", stem)
                if not match:
                    raise ValueError(f"Cannot parse MRDD file index: {stem}")
                number = int(match.group(1))
                image_name = f"MRDD/MRDD_VOC/{folder}/Images/JPG files/{stem}.jpg"
                if image_name not in members:
                    raise FileNotFoundError(image_name)
                group = f"mrrd_{surface}_{(number - 1) // args.mrrd_block_size:03d}"
                records.append({
                    "surface": surface, "number": number, "group": group,
                    "xml_name": xml_name, "image_name": image_name,
                    "dims": (w, h), "objects": objects, "class_set": sorted(class_set),
                })
    assignments = split_mrrd_groups(records, args.seed)
    with zipfile.ZipFile(args.mrrd_archive) as zf:
        for row in sorted(records, key=lambda r: (r["surface"], r["number"])):
            part = assignments[row["group"]]
            image_bytes = zf.read(row["image_name"])
            width, height = dimensions(image_bytes)
            if (width, height) != row["dims"]:
                raise ValueError(f"MRDD image/XML dimension mismatch: {row['image_name']}")
            out_name = f"mrrd_{row['surface']}_{row['number']:05d}.jpg"
            (stage / part / out_name).write_bytes(image_bytes)
            add_image(data[part], image_id, out_name, width, height, "MRDD_drone",
                      Path(row["image_name"]).name, "CC BY 4.0",
                      "VOC boxes; only Crack/Repair-only images retained", row["group"])
            classes = []
            for source_class, box, was_clipped in row["objects"]:
                cls = "crack" if source_class == "Crack" else "repair_patch"
                add_box(data[part], ann_id, image_id, cls, box, "MRDD_VOC_XML_clipped")
                ann_id += 1
                classes.append(cls)
                counts[f"mrrd_{part}_{cls}_boxes"] += 1
                if was_clipped:
                    counts["mrrd_selected_boxes_clipped"] += 1
            counts[f"mrrd_{part}_images"] += 1
            manifest.append({
                "split": part, "source": "MRDD_drone", "source_file": row["image_name"],
                "output_file": f"{part}/{out_name}", "source_group": row["group"],
                "pavement": row["surface"], "flight_height_m": "",
                "source_classes": ";".join(row["class_set"]),
                "project_classes": ";".join(sorted(set(classes))),
                "annotation_method": "VOC boxes clipped to image bounds; non-target classes excluded",
                "license": "CC BY 4.0",
            })
            image_id += 1
    counts["mrrd_selected_images_total"] = len(records)
    return image_id, ann_id


def mask_boxes(mask_bytes: bytes):
    with Image.open(io.BytesIO(mask_bytes)) as im:
        array = np.asarray(im.convert("L"))
    values = set(int(v) for v in np.unique(array))
    if not values <= {0, 255}:
        raise ValueError(f"Non-binary mask values: {sorted(values)}")
    height, width = array.shape
    foreground = array > 0
    foreground_pixels = int(foreground.sum())
    if not foreground_pixels:
        raise ValueError("Empty low-UAV crack mask")
    labels, component_count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())
    regions = ndimage.find_objects(labels)
    scale = MODEL_SIDE / max(width, height)
    boxes = []
    dropped_small = dropped_projected = 0
    for component_id, region in enumerate(regions, start=1):
        if region is None:
            continue
        if int(sizes[component_id]) < MASK_MIN_NATIVE_PIXELS:
            dropped_small += 1
            continue
        ys, xs = region
        x, y = float(xs.start), float(ys.start)
        w, h = float(xs.stop - xs.start), float(ys.stop - ys.start)
        if w * h * scale * scale < MASK_MIN_BOX_AREA_640:
            dropped_projected += 1
            continue
        boxes.append((x, y, w, h))
    if not boxes:
        raise ValueError("No mask components survived the size filters")
    return (width, height), boxes, {
        "foreground_pixels": foreground_pixels,
        "components": component_count,
        "boxes": len(boxes),
        "dropped_small": dropped_small,
        "dropped_projected": dropped_projected,
    }


def build_low_uav(args, stage, data, manifest, counts, image_id, ann_id):
    with zipfile.ZipFile(args.uav_archive) as zf, zipfile.ZipFile(args.uav_splits) as sf:
        images = {Path(n).stem: n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg"))}
        masks = {Path(n).stem: n for n in zf.namelist() if n.lower().endswith(".png")}
        if set(images) != set(masks):
            raise ValueError("Low-UAV image/mask names differ")
        with sf.open("splits/final_split_all_groups.csv") as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
        selected = [
            r for r in rows
            if r.get("source_family") == "uav_parrot"
            and r.get("uav_height_m") in {"3.0", "6.0", "10.0"}
        ]
        if len(selected) != 494 or {r["image_id"] for r in selected} != set(images):
            raise ValueError("The 494 low-UAV images do not match the published split CSV")
        for row in sorted(selected, key=lambda r: r["image_id"]):
            part, stem = row["split"], row["image_id"]
            if part not in data:
                raise ValueError(f"Unexpected split {part}")
            raw_image, raw_mask = zf.read(images[stem]), zf.read(masks[stem])
            image_size = dimensions(raw_image)
            mask_size, boxes, stats = mask_boxes(raw_mask)
            expected = (int(row["image_width"]), int(row["image_height"]))
            if image_size != mask_size or image_size != expected:
                raise ValueError(f"Low-UAV dimensions differ for {stem}: {image_size}, {mask_size}, {expected}")
            height_m = float(row["uav_height_m"])
            number = stem.rsplit("_", 1)[-1]
            chunk_size = int(row["split_chunk_size"])
            if chunk_size <= 0:
                raise ValueError(f"Invalid source split chunk size for {stem}: {chunk_size}")
            group_id = (int(number) - 1) // chunk_size
            source_group = f"{row['group']}_chunk_{group_id:03d}"
            out_name = f"uav_low_{int(height_m)}m_{number}.jpg"
            (stage / part / out_name).write_bytes(raw_image)
            add_image(data[part], image_id, out_name, *image_size, "UAV_crack_3_10m",
                      Path(images[stem]).name, "CC BY 4.0",
                      "binary segmentation mask converted to connected-component boxes",
                      source_group, height_m)
            for box in boxes:
                add_box(data[part], ann_id, image_id, "crack", box, "mask_component_bbox")
                ann_id += 1
            counts[f"uav_{part}_images"] += 1
            counts[f"uav_{part}_crack_boxes"] += len(boxes)
            counts[f"uav_{int(height_m)}m_images"] += 1
            counts["uav_mask_components_total"] += stats["components"]
            counts["uav_mask_boxes_dropped_small"] += stats["dropped_small"]
            counts["uav_mask_boxes_dropped_projected"] += stats["dropped_projected"]
            manifest.append({
                "split": part, "source": "UAV_crack_3_10m", "source_file": images[stem],
                "output_file": f"{part}/{out_name}", "source_group": source_group,
                "pavement": "", "flight_height_m": f"{height_m:g}",
                "source_classes": "Crack_mask", "project_classes": "crack",
                "annotation_method": "8-connected mask components converted to boxes",
                "license": "CC BY 4.0",
            })
            image_id += 1
    counts["uav_selected_images_total"] = len(selected)
    return image_id, ann_id


def build_ird_train_val(args, stage, data, manifest, counts, image_id, ann_id):
    """Add the spatially grouped IRD train/val partitions as auxiliary source data."""
    source = args.ird_coco
    for split in ("train", "val"):
        source_data = read_json(source / "annotations" / f"instances_{split}.json")
        source_cats = {int(c["id"]): c["name"] for c in source_data["categories"]}
        selected = [im for im in source_data["images"] if im.get("source") == "IRD_Drone"]
        selected_ids = {int(im["id"]) for im in selected}
        by_image = defaultdict(list)
        for ann in source_data["annotations"]:
            if int(ann["image_id"]) in selected_ids:
                by_image[int(ann["image_id"])].append(ann)
        for src in sorted(selected, key=lambda x: x["file_name"]):
            old_id, name = int(src["id"]), src["file_name"]
            source_path = source / split / name
            w, h = dimensions(source_path)
            if (w, h) != (int(src["width"]), int(src["height"])):
                raise ValueError(f"IRD image dimensions differ for {name}")
            out_name = f"ird_{split}_{Path(name).stem}.jpg"
            shutil.copyfile(source_path, stage / split / out_name)
            add_image(data[split], image_id, out_name, w, h, "IRD_Drone",
                      src.get("source_image_name", name), "CC BY 4.0",
                      "source bbox labels; existing GPS-spatial split preserved")
            image_classes = []
            for ann in by_image.get(old_id, []):
                cls = source_cats[int(ann["category_id"])]
                if cls not in CAT_ID:
                    raise ValueError(f"Unknown IRD class {cls}")
                x, y, bw, bh = map(float, ann["bbox"])
                if not all(math.isfinite(v) for v in (x, y, bw, bh)) or bw <= 0 or bh <= 0:
                    raise ValueError(f"Invalid IRD box in {name}: {ann['bbox']}")
                if x < 0 or y < 0 or x + bw > w + 1 or y + bh > h + 1:
                    raise ValueError(f"Out-of-bounds IRD box in {name}: {ann['bbox']}")
                add_box(data[split], ann_id, image_id, cls, (x, y, bw, bh), "IRD_source_bbox")
                ann_id += 1
                image_classes.append(cls)
                counts[f"ird_{split}_{cls}_boxes"] += 1
            counts[f"ird_{split}_images"] += 1
            manifest.append({
                "split": split, "source": "IRD_Drone", "source_file": name,
                "output_file": f"{split}/{out_name}",
                "source_group": "", "pavement": "",
                "flight_height_m": "",
                "source_classes": ";".join(sorted(set(image_classes))),
                "project_classes": ";".join(sorted(set(image_classes))),
                "annotation_method": "source bbox labels; existing GPS-spatial split preserved",
                "license": "CC BY 4.0",
            })
            image_id += 1
    return image_id, ann_id


def build_ird_external(args, stage, counts, manifest):
    source = args.ird_coco
    data = read_json(source / "annotations/instances_test.json")
    source_cats = {int(c["id"]): c["name"] for c in data["categories"]}
    by_image = defaultdict(list)
    for ann in data["annotations"]:
        by_image[int(ann["image_id"])].append(ann)
    dest = stage / "external_test/ird"
    (dest / "images").mkdir(parents=True, exist_ok=True)
    external = {
        "info": {"description": "IRD external test only; excluded from training and validation."},
        "licenses": [{"id": 1, "name": "CC BY 4.0"}],
        "images": [], "annotations": [], "categories": CATEGORIES,
    }
    ann_id = 1
    for src in sorted(data["images"], key=lambda x: x["file_name"]):
        old_id, name = int(src["id"]), src["file_name"]
        path = source / "test" / name
        w, h = dimensions(path)
        if (w, h) != (int(src["width"]), int(src["height"])):
            raise ValueError(f"IRD dimensions differ for {name}")
        out_name = f"ird_{Path(name).stem}.jpg"
        shutil.copyfile(path, dest / "images" / out_name)
        external["images"].append({
            "id": old_id, "file_name": f"images/{out_name}", "width": w, "height": h,
            "source": "IRD_Drone_external_test", "source_image_name": src.get("source_image_name", name),
            "source_license": "CC BY 4.0", "license": 1,
            "annotation_method": "existing IRD bbox labels; external test only",
        })
        image_classes = []
        for ann in by_image.get(old_id, []):
            cls = source_cats[int(ann["category_id"])]
            if cls not in CAT_ID:
                raise ValueError(f"Unknown IRD class {cls}")
            x, y, bw, bh = map(float, ann["bbox"])
            if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x + bw > w + 1 or y + bh > h + 1:
                raise ValueError(f"Invalid IRD box in {name}")
            external["annotations"].append({
                "id": ann_id, "image_id": old_id, "category_id": CAT_ID[cls],
                "bbox": [round(x, 4), round(y, 4), round(bw, 4), round(bh, 4)],
                "area": round(bw * bh, 4), "iscrowd": 0,
                "annotation_method": "IRD_source_bbox",
            })
            ann_id += 1
            image_classes.append(cls)
            counts[f"ird_external_{cls}_boxes"] += 1
        manifest.append({
            "split": "external_test", "source": "IRD_Drone", "source_file": name,
            "output_file": f"external_test/ird/images/{out_name}",
            "source_group": "existing_held_out_IRD_test", "pavement": "",
            "flight_height_m": "", "source_classes": ";".join(sorted(set(image_classes))),
            "project_classes": ";".join(sorted(set(image_classes))),
            "annotation_method": "existing bbox labels; external test only",
            "license": "CC BY 4.0",
        })
    (dest / "instances_test.json").write_text(json.dumps(external, indent=2), encoding="utf-8")
    counts["ird_external_images"] = len(external["images"])
    counts["ird_external_annotations"] = len(external["annotations"])


def split_summary(data):
    cats = {int(c["id"]): c["name"] for c in data["categories"]}
    box_counts = Counter(cats[int(a["category_id"])] for a in data["annotations"])
    image_ids = {int(i["id"]) for i in data["images"]}
    nonempty = {int(a["image_id"]) for a in data["annotations"]}
    sources = Counter(i.get("source", "unknown") for i in data["images"])
    return {
        "images": len(data["images"]),
        "annotations": len(data["annotations"]),
        "empty_images": len(image_ids - nonempty),
        "class_box_counts": dict(box_counts),
        "source_image_counts": dict(sources),
    }


def write_report(stage, args, data, manifest, counts):
    (stage / "annotations").mkdir(exist_ok=True)
    for split, payload_data in data.items():
        (stage / "annotations" / f"instances_{split}.json").write_text(
            json.dumps(payload_data, indent=2), encoding="utf-8"
        )
    fields = [
        "split", "source", "source_file", "output_file", "source_group", "pavement",
        "flight_height_m", "source_classes", "project_classes", "annotation_method", "license",
    ]
    with (stage / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    splits = {key: split_summary(value) for key, value in data.items()}
    external_data = read_json(stage / "external_test/ird/instances_test.json")
    report = {
        "dataset": "curated_final_training_dataset_v2",
        "training_started": False,
        "classes": list(CLASSES),
        "splits": splits,
        "external_test_ird": split_summary(external_data),
        "source_quality_actions": dict(sorted(counts.items())),
        "mask_to_box": {
            "connectivity": 8,
            "min_component_pixels_native": MASK_MIN_NATIVE_PIXELS,
            "min_projected_box_area_at_640": MASK_MIN_BOX_AREA_640,
            "input_side": MODEL_SIDE,
        },
        "limitations": [
            "MRDD Pothole was quarantined after visual review found most sampled boxes on drainage/manhole covers or unclear regions.",
            "MRDD Abscission, Rut, and Undulation are outside the existing three-class model schema; any image containing one is excluded to avoid silent missing labels.",
            "Pothole training/validation boxes come from RDD and IRD (291 train, 112 validation). The MRDD/UAV main test has no potholes; IRD test is an earlier-used source-transfer diagnostic, not a blind target-camera benchmark.",
            "Low-alt UAV mask components are derived detector boxes; one continuous crack may become several boxes, and mask/image alignment needs visual review.",
            "The downloaded sources contain almost no confirmed clean target-camera background images. Add clean and damaged images from the actual camera/flight setup before judging false positives.",
            "MRDD flight altitude is not recorded in the local archive.",
            "IRD train/validation are included as auxiliary domain data; prior model results showed poor transfer to its held-out locations. The separate IRD test split was used in an earlier project evaluation and is not a blind benchmark.",
        ],
        "source_paths": {k: str(v) for k, v in {
            "rdd_coco": args.rdd_coco, "mrrd_archive": args.mrrd_archive,
            "uav_archive": args.uav_archive, "uav_splits": args.uav_splits,
            "ird_coco": args.ird_coco,
        }.items()},
        "mrrd_seed": args.seed,
        "mrrd_contiguous_filename_block_size": args.mrrd_block_size,
    }
    (stage / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (stage / "classes.json").write_text(json.dumps(CATEGORIES, indent=2), encoding="utf-8")
    lines = [
        "# Curated Drone Road-Damage Dataset v2",
        "",
        "Local COCO dataset prepared for TI YOLOX-S-Lite. Data preparation only; training has not been run.",
        "",
        "## Main splits",
        "",
        "| Split | Images | Boxes | Crack | Pothole | Repair patch |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        row = splits[split]
        cc = row["class_box_counts"]
        lines.append(f"| {split} | {row['images']} | {row['annotations']} | {cc.get('crack', 0)} | {cc.get('pothole', 0)} | {cc.get('repair_patch', 0)} |")
    lines += [
        "",
        "## Source selection",
        "",
        "- RDD2022 China Drone: existing COCO conversion; original train and validation split preserved. The same 2,401 images also appear in the raw archive and old RDD+IRD merge; those copies were not counted again.",
        "- MRDD: drone asphalt and concrete only. XML is authoritative; the bundled YOLO class IDs are inconsistent. Keep only complete images with Crack and/or Repair annotations, mapped to crack and repair_patch. Exclude MRDD Pothole, Abscission, Rut, and Undulation images from this three-class dataset.",
        "- UAV 3/6/10 m: preserve official train/validation/test split. Convert 8-connected components from the binary crack masks into boxes. This is a derived label format, not an original detector annotation.",
        "- IRD: preserve the existing GPS-spatial train and validation splits as auxiliary crack/pothole data; keep its GPS-spatial test split separate under external_test/ird.",
        "",
        "## Limitations that affect training",
        "",
        "The main dataset has 291 pothole boxes in train and 112 in validation, mostly from RDD and IRD. The MRDD/UAV main test contains no potholes. IRD adds needed examples but differs in viewpoint/lighting; an earlier model transferred poorly to its held-out locations, so do not treat these counts as proof of target-camera performance.",
        "",
        "The low-altitude masks are crack-only and all positive. Converted components may split one crack into several boxes. Inspect the derived labels before claiming box-level accuracy. The available sources have almost no confirmed clean backgrounds; collect clean frames using the project camera.",
        "",
        "The MRDD archive does not record capture altitude. The 3/6/10 m UAV subset is the closest height match but has cracks only.",
        "",
        "## Local evidence files",
        "",
        "- annotations/instances_train.json, instances_val.json, instances_test.json: main COCO splits.",
        "- external_test/ird/instances_test.json: separate IRD source-transfer diagnostic; not a blind benchmark.",
        "- manifest.csv: per-image provenance, split, class mapping, annotation method, and license.",
        "- quality_report.json: counts, filtering rules, and limitations.",
        "",
        "## Upstream sources and licenses",
        "",
        "- RDD2022: [official repository](https://github.com/sekilab/RoadDamageDetector), CC BY-SA 4.0.",
        "- MRDD: [dataset DOI](https://doi.org/10.5281/zenodo.15647607), CC BY 4.0; paper DOI 10.1016/j.autcon.2026.106874.",
        "- UAV crack masks: [dataset DOI](https://doi.org/10.5281/zenodo.22697998), CC BY 4.0.",
        "- IRD: [dataset DOI](https://doi.org/10.5281/zenodo.21370736), CC BY 4.0; source GPS-spatial train/val are auxiliary data and the test split remains separate.",
        "",
        "This data folder is ignored by Git. Follow each source license and cite upstream sources for academic or student work. Review redistribution terms before sharing derived images.",
        "",
    ]
    (stage / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = arguments()
    for path in (args.rdd_coco, args.mrrd_archive, args.uav_archive, args.uav_splits, args.ird_coco):
        if not path.exists():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    stage = output.with_name(output.name + ".building")
    if stage.exists():
        raise FileExistsError(f"Inspect the prior partial build before retrying: {stage}")
    stage.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (stage / split).mkdir()
    data = {split: payload() for split in ("train", "val", "test")}
    manifest = []
    counts = Counter()
    image_id = ann_id = 1
    try:
        image_id, ann_id = build_rdd(args, stage, data, manifest, counts, image_id, ann_id)
        image_id, ann_id = build_mrrd(args, stage, data, manifest, counts, image_id, ann_id)
        image_id, ann_id = build_low_uav(args, stage, data, manifest, counts, image_id, ann_id)
        image_id, ann_id = build_ird_train_val(args, stage, data, manifest, counts, image_id, ann_id)
        build_ird_external(args, stage, counts, manifest)
        write_report(stage, args, data, manifest, counts)
        if output.exists():
            output.rmdir()
        stage.replace(output)
    except Exception:
        # Leave the staging directory intact for inspection; never publish a partial dataset.
        raise
    print(f"Prepared dataset: {output}")
    for split, item in {key: split_summary(value) for key, value in data.items()}.items():
        print(f"{split}: {item['images']} images, {item['annotations']} boxes, classes={item['class_box_counts']}, sources={item['source_image_counts']}")
    print("IRD GPS-spatial train/val are auxiliary source data; its separate test split remains external.")


if __name__ == "__main__":
    main()

