#!/usr/bin/env python3
"""Build a local COCO dataset from the IRD drone subset and prepared RDD COCO data.

The script keeps source archives untouched, maps both sources to the project's
three classes, and writes the merged dataset atomically. It does not train a model.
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
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ("crack", "pothole", "repair_patch")
CATEGORY_ID = {name: index + 1 for index, name in enumerate(CLASSES)}
CATEGORIES = [
    {"id": CATEGORY_ID["crack"], "name": "crack", "supercategory": "road_damage"},
    {"id": CATEGORY_ID["pothole"], "name": "pothole", "supercategory": "road_damage"},
    {"id": CATEGORY_ID["repair_patch"], "name": "repair_patch", "supercategory": "road_surface"},
]
DATA_LICENSES = [
    {"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"},
    {"id": 2, "name": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/"},
]
IRD_CLASS_MAP = {0: "crack", 1: "crack", 2: "crack", 3: "pothole"}
IRD_SPEED_BUMP_ID = 4
IMAGE_MEMBER_RE = re.compile(r"(?:^|/)Drone_(\d+)\.jpg$", re.IGNORECASE)
LABEL_MEMBER_RE = re.compile(r"(?:^|/)Drone_(\d+)\.txt$", re.IGNORECASE)


def jpeg_size(data: bytes, name: str) -> tuple[int, int]:
    """Read JPEG dimensions without adding an image-library dependency."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError(f"Not a JPEG image: {name}")
    index = 2
    sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while index < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
            continue
        if index + 2 > len(data):
            break
        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2 or index + segment_length > len(data):
            break
        if marker in sof_markers and segment_length >= 7:
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            if width > 0 and height > 0:
                return width, height
            break
        index += segment_length
    raise ValueError(f"Could not read JPEG dimensions: {name}")


def read_ird_image_members(archive: zipfile.ZipFile) -> dict[int, str]:
    result: dict[int, str] = {}
    for name in archive.namelist():
        match = IMAGE_MEMBER_RE.search(name)
        if not match:
            continue
        image_id = int(match.group(1))
        if image_id in result:
            raise ValueError(f"Duplicate IRD drone image number {image_id}: {name}")
        result[image_id] = name
    return result


def read_ird_labels(archive: zipfile.ZipFile) -> dict[int, list[tuple[int, float, float, float, float]]]:
    result: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for name in archive.namelist():
        match = LABEL_MEMBER_RE.search(name)
        if not match:
            continue
        image_id = int(match.group(1))
        if image_id in result:
            raise ValueError(f"Duplicate IRD drone label number {image_id}: {name}")
        objects = []
        for line_number, line in enumerate(archive.read(name).decode("utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Expected 5 YOLO fields in {name}:{line_number}")
            try:
                class_id = int(fields[0])
                xc, yc, box_w, box_h = map(float, fields[1:])
            except ValueError as exc:
                raise ValueError(f"Invalid YOLO row in {name}:{line_number}") from exc
            if class_id not in {0, 1, 2, 3, IRD_SPEED_BUMP_ID}:
                raise ValueError(f"Unknown IRD class id {class_id} in {name}:{line_number}")
            values = (xc, yc, box_w, box_h)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite YOLO coordinate in {name}:{line_number}")
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and box_w > 0 and box_h > 0):
                raise ValueError(f"Invalid normalized box in {name}:{line_number}: {values}")
            if xc - box_w / 2 < -1e-6 or yc - box_h / 2 < -1e-6 or xc + box_w / 2 > 1 + 1e-6 or yc + box_h / 2 > 1 + 1e-6:
                raise ValueError(f"Box extends outside its image in {name}:{line_number}: {values}")
            objects.append((class_id, xc, yc, box_w, box_h))
        result[image_id] = objects
    return result


def read_ird_metadata(archive: zipfile.ZipFile) -> dict[int, dict[str, str]]:
    csv_name = next((name for name in archive.namelist() if name.lower().endswith(".csv")), None)
    if csv_name is None:
        raise ValueError("IRD GPS archive has no CSV file")
    with archive.open(csv_name) as source:
        rows = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig"))
        result: dict[int, dict[str, str]] = {}
        for row in rows:
            if row.get("source") != "Drone":
                continue
            match = re.fullmatch(r"Drone_(\d+)\.jpg", row.get("image_name", ""), re.IGNORECASE)
            if not match:
                raise ValueError(f"Unexpected IRD drone image name in GPS table: {row.get('image_name')}")
            image_id = int(match.group(1))
            if image_id in result:
                raise ValueError(f"Duplicate IRD drone GPS row for image {image_id}")
            for key in ("lat", "lon"):
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Missing or invalid {key} for Drone_{image_id:04d}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {key} for Drone_{image_id:04d}")
            result[image_id] = row
    return result


def spatial_components(metadata: dict[int, dict[str, str]], cell_degrees: float) -> dict[int, int]:
    """Group touching 8-neighbour GPS grid cells so nearby frames stay together."""
    if cell_degrees <= 0:
        raise ValueError("--spatial-cell-degrees must be positive")
    cells_by_image: dict[int, tuple[int, int]] = {}
    occupied: set[tuple[int, int]] = set()
    for image_id, row in metadata.items():
        cell = (math.floor(float(row["lat"]) / cell_degrees), math.floor(float(row["lon"]) / cell_degrees))
        cells_by_image[image_id] = cell
        occupied.add(cell)

    components: list[set[tuple[int, int]]] = []
    remaining = set(occupied)
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        component = {start}
        stack = [start]
        while stack:
            lat_cell, lon_cell = stack.pop()
            for dlat in (-1, 0, 1):
                for dlon in (-1, 0, 1):
                    neighbor = (lat_cell + dlat, lon_cell + dlon)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        stack.append(neighbor)
        components.append(component)
    components.sort(key=lambda cells: min(cells))
    cell_to_component = {cell: index for index, cells in enumerate(components) for cell in cells}
    return {image_id: cell_to_component[cell] for image_id, cell in cells_by_image.items()}


def choose_group_subset(
    groups: list[int],
    stats: dict[int, dict[str, object]],
    target_images: int,
    target_class_counts: dict[str, float],
) -> set[int]:
    """Choose a deterministic subset near a split target, keeping crack and pothole present."""
    if not groups:
        raise ValueError("No spatial groups remain for a requested split")
    candidates: list[tuple[float, tuple[int, ...]]] = []
    if len(groups) <= 20:
        masks = range(1, 1 << len(groups))
        subsets = (
            tuple(groups[index] for index in range(len(groups)) if mask & (1 << index))
            for mask in masks
        )
    else:
        ordered = sorted(groups, key=lambda group: (-int(stats[group]["images"]), group))
        generated: list[tuple[int, ...]] = []
        for start in range(min(8, len(ordered))):
            subset: list[int] = []
            total = 0
            for group in ordered[start:]:
                subset.append(group)
                total += int(stats[group]["images"])
                if total >= target_images:
                    generated.append(tuple(subset))
                    break
        subsets = iter(generated)
    total_images = sum(int(stats[group]["images"]) for group in groups)
    for subset in subsets:
        image_count = sum(int(stats[group]["images"]) for group in subset)
        counts = Counter()
        for group in subset:
            counts.update(stats[group]["class_counts"])
        if counts["crack"] == 0 or counts["pothole"] == 0:
            continue
        image_error = abs(image_count - target_images) / max(1, total_images)
        class_error = sum(
            abs(counts[name] - target_class_counts[name]) / max(1.0, target_class_counts[name])
            for name in ("crack", "pothole")
        )
        candidates.append((image_error + 0.15 * class_error, tuple(sorted(subset))))
    if not candidates:
        raise ValueError("Could not form a location-held-out split containing both crack and pothole")
    return set(min(candidates, key=lambda item: (item[0], item[1]))[1])


def assign_ird_splits(
    metadata: dict[int, dict[str, str]],
    labels: dict[int, list[tuple[int, float, float, float, float]]],
    cell_degrees: float,
) -> tuple[dict[int, str], dict[str, object]]:
    component_ids = spatial_components(metadata, cell_degrees)
    stats: dict[int, dict[str, object]] = {}
    for component in set(component_ids.values()):
        image_ids = [image_id for image_id, group in component_ids.items() if group == component]
        counts = Counter()
        for image_id in image_ids:
            for class_id, *_ in labels[image_id]:
                mapped = IRD_CLASS_MAP.get(class_id)
                if mapped:
                    counts[mapped] += 1
        stats[component] = {"images": len(image_ids), "class_counts": counts, "image_ids": image_ids}
    ordered = sorted(stats, key=lambda group: (-int(stats[group]["images"]), group))
    if len(ordered) < 3:
        raise ValueError("GPS data produced fewer than three separated spatial groups; cannot create train/val/test safely")
    anchor = ordered[0]
    candidates = ordered[1:]
    total_images = len(metadata)
    total_counts = Counter()
    for item in stats.values():
        total_counts.update(item["class_counts"])
    val_target = round(total_images * 0.15)
    val_targets = {name: total_counts[name] * 0.15 for name in ("crack", "pothole")}
    val_groups = choose_group_subset(candidates, stats, val_target, val_targets)
    remaining = [group for group in candidates if group not in val_groups]
    test_target = round(total_images * 0.15)
    test_targets = {name: total_counts[name] * 0.15 for name in ("crack", "pothole")}
    test_groups = choose_group_subset(remaining, stats, test_target, test_targets)
    train_groups = set(ordered) - val_groups - test_groups
    split_by_group = {group: "train" for group in train_groups}
    split_by_group.update({group: "val" for group in val_groups})
    split_by_group.update({group: "test" for group in test_groups})
    result = {image_id: split_by_group[group] for image_id, group in component_ids.items()}
    for split in ("train", "val", "test"):
        class_counts = Counter()
        for image_id, assigned in result.items():
            if assigned != split:
                continue
            for class_id, *_ in labels[image_id]:
                mapped = IRD_CLASS_MAP.get(class_id)
                if mapped:
                    class_counts[mapped] += 1
        if not class_counts["crack"] or not class_counts["pothole"]:
            raise ValueError(f"IRD {split} split lacks crack or pothole objects")
    split_summary = {
        "method": "8-neighbour connected components of latitude/longitude grid cells",
        "cell_degrees": cell_degrees,
        "ratios_requested": {"train": 0.70, "val": 0.15, "test": 0.15},
        "components": len(stats),
        "split_group_counts": {
            split: sum(group in groups for group in stats)
            for split, groups in (("train", train_groups), ("val", val_groups), ("test", test_groups))
        },
        "split_image_counts": {
            split: sum(assigned == split for assigned in result.values())
            for split in ("train", "val", "test")
        },
    }
    return result, split_summary


def read_rdd_split(root: Path, split: str) -> tuple[list[dict], list[dict], dict[int, str]]:
    candidates = [
        (root / "annotations" / f"instances_{split}2017.json", root / f"{split}2017"),
        (root / "annotations" / f"instances_{split}.json", root / split),
    ]
    selected = next(((ann, images) for ann, images in candidates if ann.is_file() and images.is_dir()), None)
    if selected is None:
        raise FileNotFoundError(f"Cannot locate prepared RDD COCO {split} split under {root}")
    annotation_file, image_dir = selected
    payload = json.loads(annotation_file.read_text(encoding="utf-8"))
    source_categories = {int(category["id"]): category["name"] for category in payload.get("categories", [])}
    category_map = {}
    for source_id, name in source_categories.items():
        normalized = name.strip().lower().replace(" ", "_")
        if normalized in {"block_crack", "d00", "d10", "d20"}:
            normalized = "crack"
        elif normalized == "d40":
            normalized = "pothole"
        elif normalized == "repair":
            normalized = "repair_patch"
        if normalized not in CATEGORY_ID:
            raise ValueError(f"Unsupported RDD category {name!r} in {annotation_file}")
        category_map[source_id] = CATEGORY_ID[normalized]
    image_ids = {int(image["id"]): image for image in payload.get("images", [])}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            raise ValueError(f"RDD annotation references unknown image id {image_id}")
        category_id = int(annotation["category_id"])
        if category_id not in category_map:
            raise ValueError(f"RDD annotation references unknown category id {category_id}")
        x, y, width, height = map(float, annotation["bbox"])
        image = image_ids[image_id]
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError(f"Invalid RDD box in {annotation_file}, image id {image_id}")
        if x < -1e-6 or y < -1e-6 or x + width > int(image["width"]) + 1e-4 or y + height > int(image["height"]) + 1e-4:
            raise ValueError(f"RDD box extends outside image id {image_id} in {annotation_file}")
        annotations_by_image[image_id].append({
            "category_id": category_map[category_id],
            "bbox": [x, y, width, height],
            "area": float(annotation.get("area", width * height)),
            "iscrowd": int(annotation.get("iscrowd", 0)),
        })
    records = []
    for image_id, image in sorted(image_ids.items(), key=lambda item: item[1]["file_name"]):
        source_name = Path(image["file_name"]).name
        source_path = image_dir / source_name
        if not source_path.is_file():
            raise FileNotFoundError(f"RDD image referenced by COCO is missing: {source_path}")
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions for RDD image {source_path}")
        records.append({
            "source": "RDD2022_China_Drone",
            "source_split": split,
            "source_name": source_name,
            "source_path": source_path,
            "output_name": f"rdd_{split}_{source_name}",
            "width": width,
            "height": height,
            "objects": annotations_by_image.get(image_id, []),
            "metadata": {},
            "license": 2,
        })
    return records, [], category_map


def validate_split(payload: dict, image_dir: Path) -> None:
    image_by_id = {int(image["id"]): image for image in payload["images"]}
    image_ids = set(image_by_id)
    if len(image_ids) != len(payload["images"]):
        raise ValueError("Duplicate COCO image ids in generated split")
    if len({image["file_name"] for image in payload["images"]}) != len(payload["images"]):
        raise ValueError("Duplicate COCO image filenames in generated split")
    categories = {int(category["id"]) for category in payload["categories"]}
    if categories != set(CATEGORY_ID.values()):
        raise ValueError("Generated COCO categories do not match the project class map")
    for image in payload["images"]:
        if not (image_dir / image["file_name"]).is_file():
            raise FileNotFoundError(f"Generated COCO entry has no image: {image['file_name']}")
    for annotation in payload["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            raise ValueError("Generated annotation references an unknown image")
        if int(annotation["category_id"]) not in categories:
            raise ValueError("Generated annotation references an unknown category")
        x, y, width, height = map(float, annotation["bbox"])
        if width <= 0 or height <= 0 or not all(math.isfinite(v) for v in (x, y, width, height)):
            raise ValueError("Generated COCO annotation has an invalid box")
        image = image_by_id[image_id]
        if x < -1e-6 or y < -1e-6 or x + width > int(image["width"]) + 1e-4 or y + height > int(image["height"]) + 1e-4:
            raise ValueError(f"Generated COCO box extends outside image {image['file_name']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rdd-coco", required=True, type=Path, help="Prepared RDD COCO directory")
    parser.add_argument("--ird-images-part1", required=True, type=Path)
    parser.add_argument("--ird-images-part2", required=True, type=Path)
    parser.add_argument("--ird-labels", required=True, type=Path)
    parser.add_argument("--ird-gps", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New local output directory; must not exist")
    parser.add_argument("--spatial-cell-degrees", type=float, default=0.005)
    args = parser.parse_args()

    rdd_root = args.rdd_coco.resolve()
    output = args.output.resolve()
    input_archives = [args.ird_images_part1.resolve(), args.ird_images_part2.resolve(), args.ird_labels.resolve(), args.ird_gps.resolve()]
    for path in input_archives:
        if not path.is_file():
            raise FileNotFoundError(f"IRD archive not found: {path}")
    if not rdd_root.is_dir():
        raise FileNotFoundError(f"Prepared RDD COCO directory not found: {rdd_root}")
    if output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")

    with zipfile.ZipFile(input_archives[0]) as image_zip_1, zipfile.ZipFile(input_archives[1]) as image_zip_2, zipfile.ZipFile(input_archives[2]) as label_zip, zipfile.ZipFile(input_archives[3]) as gps_zip:
        image_members = read_ird_image_members(image_zip_1)
        image_members_2 = read_ird_image_members(image_zip_2)
        overlap = image_members.keys() & image_members_2.keys()
        if overlap:
            raise ValueError(f"IRD image archives overlap at ids: {sorted(overlap)[:10]}")
        part1_ids = set(image_members)
        image_members.update(image_members_2)
        labels = read_ird_labels(label_zip)
        metadata = read_ird_metadata(gps_zip)
        image_ids = set(image_members)
        if image_ids != set(labels) or image_ids != set(metadata):
            raise ValueError(
                "IRD drone image/label/GPS mismatch: "
                f"images={len(image_ids)}, labels={len(labels)}, gps={len(metadata)}; "
                f"image_without_label={sorted(image_ids - set(labels))[:5]}, "
                f"label_without_image={sorted(set(labels) - image_ids)[:5]}, "
                f"image_without_gps={sorted(image_ids - set(metadata))[:5]}"
            )
        if len(image_ids) != 2162:
            raise ValueError(f"Expected 2162 IRD drone images, found {len(image_ids)}")
        ird_splits, spatial_summary = assign_ird_splits(metadata, labels, args.spatial_cell_degrees)

        rdd_train, _, _ = read_rdd_split(rdd_root, "train")
        rdd_val, _, _ = read_rdd_split(rdd_root, "val")
        if len(rdd_train) != 1921 or len(rdd_val) != 480:
            raise ValueError(f"Expected prepared RDD split sizes 1921/480; found {len(rdd_train)}/{len(rdd_val)}")

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
        try:
            split_images: dict[str, list[dict]] = {split: [] for split in ("train", "val", "test")}
            split_annotations: dict[str, list[dict]] = {split: [] for split in ("train", "val", "test")}
            split_counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
            manifest_rows: list[dict[str, str | int]] = []
            boundary_rounding_clips = 0
            annotation_id = {split: 1 for split in ("train", "val", "test")}
            image_id_out = {split: 1 for split in ("train", "val", "test")}

            for split in ("train", "val"):
                for record in (rdd_train if split == "train" else rdd_val):
                    image_dir = temporary / split
                    image_dir.mkdir(parents=True, exist_ok=True)
                    target = image_dir / record["output_name"]
                    shutil.copyfile(record["source_path"], target)
                    actual_width, actual_height = jpeg_size(target.read_bytes(), str(target))
                    if (actual_width, actual_height) != (record["width"], record["height"]):
                        raise ValueError(
                            f"RDD COCO dimensions disagree with JPEG header for {record['source_name']}: "
                            f"COCO={record['width']}x{record['height']}, JPEG={actual_width}x{actual_height}"
                        )
                    out_image = {
                        "id": image_id_out[split],
                        "file_name": record["output_name"],
                        "width": record["width"],
                        "height": record["height"],
                        "source": record["source"],
                        "source_image_name": record["source_name"],
                        "license": record["license"],
                    }
                    split_images[split].append(out_image)
                    for obj in record["objects"]:
                        split_annotations[split].append({
                            "id": annotation_id[split],
                            "image_id": image_id_out[split],
                            "category_id": obj["category_id"],
                            "bbox": obj["bbox"],
                            "area": obj["area"],
                            "iscrowd": obj["iscrowd"],
                        })
                        split_counts[split][obj["category_id"]] += 1
                        annotation_id[split] += 1
                    manifest_rows.append({
                        "output_split": split,
                        "source": record["source"],
                        "source_image": record["source_name"],
                        "output_image": f"{split}/{record['output_name']}",
                        "latitude": "",
                        "longitude": "",
                        "alt_m": "",
                        "target_box_count": len(record["objects"]),
                    })
                    image_id_out[split] += 1

            for image_id in sorted(image_ids):
                source_member = image_members[image_id]
                split = ird_splits[image_id]
                with (image_zip_1 if image_id in part1_ids else image_zip_2).open(source_member) as file:
                    image_bytes = file.read()
                width, height = jpeg_size(image_bytes, source_member)
                output_name = f"ird_drone_{image_id:04d}.jpg"
                image_dir = temporary / split
                image_dir.mkdir(parents=True, exist_ok=True)
                (image_dir / output_name).write_bytes(image_bytes)
                out_image = {
                    "id": image_id_out[split],
                    "file_name": output_name,
                    "width": width,
                    "height": height,
                    "source": "IRD_Drone",
                    "source_image_name": f"Drone_{image_id:04d}.jpg",
                    "latitude": float(metadata[image_id]["lat"]),
                    "longitude": float(metadata[image_id]["lon"]),
                    "license": 1,
                }
                if metadata[image_id].get("alt_m", "").strip():
                    out_image["alt_m"] = metadata[image_id]["alt_m"]
                split_images[split].append(out_image)
                output_boxes = 0
                for class_id, xc, yc, box_w, box_h in labels[image_id]:
                    class_name = IRD_CLASS_MAP.get(class_id)
                    if class_name is None:
                        continue
                    x1 = (xc - box_w / 2) * width
                    y1 = (yc - box_h / 2) * height
                    x2 = (xc + box_w / 2) * width
                    y2 = (yc + box_h / 2) * height
                    if min(x1, y1, width - x2, height - y2) < 0:
                        excess = max(-x1, -y1, x2 - width, y2 - height, 0.0)
                        if excess > 0.01:
                            raise ValueError(
                                f"IRD box exceeds image boundary by {excess:.6f}px in Drone_{image_id:04d}; "
                                "refusing to alter a non-rounding annotation"
                            )
                        boundary_rounding_clips += 1
                        x1, y1 = max(0.0, x1), max(0.0, y1)
                        x2, y2 = min(float(width), x2), min(float(height), y2)
                    x, y = x1, y1
                    pixel_w, pixel_h = x2 - x1, y2 - y1
                    split_annotations[split].append({
                        "id": annotation_id[split],
                        "image_id": image_id_out[split],
                        "category_id": CATEGORY_ID[class_name],
                        "bbox": [x, y, pixel_w, pixel_h],
                        "area": pixel_w * pixel_h,
                        "iscrowd": 0,
                    })
                    split_counts[split][CATEGORY_ID[class_name]] += 1
                    annotation_id[split] += 1
                    output_boxes += 1
                manifest_rows.append({
                    "output_split": split,
                    "source": "IRD_Drone",
                    "source_image": f"Drone_{image_id:04d}.jpg",
                    "output_image": f"{split}/{output_name}",
                    "latitude": metadata[image_id]["lat"],
                    "longitude": metadata[image_id]["lon"],
                    "alt_m": metadata[image_id].get("alt_m", ""),
                    "target_box_count": output_boxes,
                })
                image_id_out[split] += 1

            for split in ("train", "val", "test"):
                image_dir = temporary / split
                image_dir.mkdir(parents=True, exist_ok=True)
                payload = {
                    "info": {
                        "description": "Merged RDD2022 China Drone and IRD-Dataset drone road-damage dataset",
                        "version": "1.0",
                        "split": split,
                    },
                    "images": split_images[split],
                    "annotations": split_annotations[split],
                    "categories": CATEGORIES,
                    "licenses": DATA_LICENSES,
                }
                validate_split(payload, image_dir)
                (temporary / "annotations").mkdir(parents=True, exist_ok=True)
                (temporary / "annotations" / f"instances_{split}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )

            manifest_rows.sort(key=lambda row: (str(row["output_split"]), str(row["source"]), str(row["source_image"])))
            with (temporary / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "output_split", "source", "source_image", "output_image", "latitude", "longitude", "alt_m", "target_box_count"
                ])
                writer.writeheader()
                writer.writerows(manifest_rows)

            summary = {
                "dataset": "Merged RDD2022 China Drone + IRD-Dataset Drone",
                "classes": list(CLASSES),
                "total_images": sum(len(split_images[split]) for split in split_images),
                "source_images": {
                    "RDD2022_China_Drone": len(rdd_train) + len(rdd_val),
                    "IRD_Drone": len(image_ids),
                },
                "rounding_only_boundary_clips": boundary_rounding_clips,
                "split_policy": {
                    "rdd": "Preserve the prepared source train/validation split; no RDD test labels are available in this prepared subset.",
                    "ird": spatial_summary,
                },
                "splits": {},
                "class_mapping": {
                    "IRD_D00_D10_D20": "crack",
                    "IRD_D40": "pothole",
                    "IRD_SpeedBump": "excluded as a target; images remain, and may become background examples",
                    "RDD_D00_D10_D20_Block_crack": "crack",
                    "RDD_D40": "pothole",
                    "RDD_Repair": "repair_patch",
                },
                "source_data_are_not_redistributed_by_this_project": True,
            }
            for split in ("train", "val", "test"):
                counts = split_counts[split]
                summary["splits"][split] = {
                    "images": len(split_images[split]),
                    "annotations": len(split_annotations[split]),
                    "empty_images": len(split_images[split]) - len({a["image_id"] for a in split_annotations[split]}),
                    "class_box_counts": {name: counts[CATEGORY_ID[name]] for name in CLASSES},
                    "source_image_counts": dict(Counter(image["source"] for image in split_images[split])),
                }
            (temporary / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary.rename(output)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    print(f"Prepared merged COCO dataset: {output}")
    print(f"Images: {sum(len(split_images[s]) for s in split_images)}")
    for split in ("train", "val", "test"):
        counts = split_counts[split]
        print(
            f"{split}: images={len(split_images[split])}, boxes={len(split_annotations[split])}, "
            + ", ".join(f"{name}={counts[CATEGORY_ID[name]]}" for name in CLASSES)
        )


if __name__ == "__main__":
    main()
