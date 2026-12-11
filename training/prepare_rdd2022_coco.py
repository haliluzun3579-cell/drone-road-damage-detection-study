#!/usr/bin/env python3
"""Convert the RDD2022 China Drone VOC archive into a reproducible COCO split.

This script prepares data only; it does not train a model.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "RDD2022_China_Drone.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "rdd2022_coco"

# Category IDs must remain stable and contiguous for YOLOX's COCODataset.
CATEGORY_ID = {"crack": 1, "pothole": 2, "repair_patch": 3}
SOURCE_CLASS_MAP = {
    "D00": "crack",
    "D10": "crack",
    "D20": "crack",
    "Block crack": "crack",
    "D40": "pothole",
    "Repair": "repair_patch",
}
CATEGORIES = [
    {"id": 1, "name": "crack", "supercategory": "road_damage"},
    {"id": 2, "name": "pothole", "supercategory": "road_damage"},
    {"id": 3, "name": "repair_patch", "supercategory": "road_surface"},
]
IMAGE_PREFIX = "China_Drone/train/images/"
XML_PREFIX = "China_Drone/train/annotations/xmls/"


def numeric_suffix(path: str) -> int:
    match = re.search(r"(\d+)$", Path(path).stem)
    if not match:
        raise ValueError(f"Expected an indexed China Drone filename: {path}")
    return int(match.group(1))


def find_member_by_stem(names: list[str], prefix: str, suffix: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in names:
        if name.startswith(prefix) and name.lower().endswith(suffix):
            stem = Path(name).stem
            if stem in result:
                raise ValueError(f"Duplicate file stem in archive: {stem}")
            result[stem] = name
    return result


def parse_voc(xml_bytes: bytes, image_id: int) -> tuple[int, int, list[dict]]:
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    if size is None:
        raise ValueError(f"XML has no <size> element: image id {image_id}")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for id {image_id}: {width}x{height}")

    rows = []
    for obj in root.findall("object"):
        source_name = (obj.findtext("name") or "").strip()
        if source_name not in SOURCE_CLASS_MAP:
            raise ValueError(f"Unknown source class {source_name!r}; refusing silent label loss.")
        category_name = SOURCE_CLASS_MAP[source_name]
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Object without <bndbox> in image id {image_id}")
        # Pascal VOC coordinates are 1-based with an inclusive maximum.
        x1 = max(0.0, float(box.findtext("xmin")) - 1.0)
        y1 = max(0.0, float(box.findtext("ymin")) - 1.0)
        x2 = min(float(width), float(box.findtext("xmax")))
        y2 = min(float(height), float(box.findtext("ymax")))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"Degenerate box in image id {image_id}: {source_name}")
        rows.append({
            "category_id": CATEGORY_ID[category_name],
            "bbox": [x1, y1, box_width, box_height],
            "area": box_width * box_height,
            "iscrowd": 0,
        })
    return width, height, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    args = parser.parse_args()

    archive = args.archive.resolve()
    output = args.output.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive}")
    if not 0.05 <= args.validation_ratio <= 0.40:
        raise ValueError("--validation-ratio must be between 0.05 and 0.40")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        image_members = find_member_by_stem(names, IMAGE_PREFIX, ".jpg")
        xml_members = find_member_by_stem(names, XML_PREFIX, ".xml")
        if not image_members:
            raise ValueError(f"No JPG images found under {IMAGE_PREFIX}")
        if image_members.keys() != xml_members.keys():
            only_images = sorted(image_members.keys() - xml_members.keys())[:5]
            only_xml = sorted(xml_members.keys() - image_members.keys())[:5]
            raise ValueError(f"Image/XML mismatch; images without XML={only_images}; XML without image={only_xml}")

        ordered_stems = sorted(image_members, key=lambda stem: numeric_suffix(stem))
        split_at = round(len(ordered_stems) * (1.0 - args.validation_ratio))
        split_at = min(max(1, split_at), len(ordered_stems) - 1)
        splits = {
            "train2017": ordered_stems[:split_at],
            "val2017": ordered_stems[split_at:],
        }

        (output / "annotations").mkdir(parents=True, exist_ok=True)
        for split_name, stems in splits.items():
            (output / split_name).mkdir(parents=True, exist_ok=True)
            coco_images, coco_annotations = [], []
            instance_id = 1
            class_counts = Counter()

            for stem in stems:
                image_id = numeric_suffix(stem) + 1
                image_name = Path(image_members[stem]).name
                xml_bytes = zf.read(xml_members[stem])
                width, height, objects = parse_voc(xml_bytes, image_id)

                image_target = output / split_name / image_name
                with zf.open(image_members[stem]) as source, image_target.open("wb") as target:
                    shutil.copyfileobj(source, target)

                coco_images.append({
                    "id": image_id,
                    "file_name": image_name,
                    "width": width,
                    "height": height,
                })
                for obj in objects:
                    obj["id"] = instance_id
                    obj["image_id"] = image_id
                    instance_id += 1
                    coco_annotations.append(obj)
                    class_counts[obj["category_id"]] += 1

            annotation_path = output / "annotations" / (
                "instances_train2017.json" if split_name == "train2017"
                else "instances_val2017.json"
            )
            payload = {
                "info": {"description": "RDD2022 China Drone subset, converted from Pascal VOC"},
                "licenses": [],
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": CATEGORIES,
            }
            annotation_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"{split_name}: {len(coco_images)} images, "
                f"{len(coco_annotations)} boxes; "
                f"crack={class_counts[1]}, pothole={class_counts[2]}, "
                f"repair_patch={class_counts[3]}"
            )

    print(f"Split rule: filename order; first {split_at} train, remainder validation.")
    print(f"Prepared dataset: {output}")


if __name__ == "__main__":
    main()
