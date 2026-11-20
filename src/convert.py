"""Convert Pascal VOC XML annotations to YOLO .txt format."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Optional

from src.constants import CLASS_MAP


def parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[Tuple[int, float, float, float, float]]]:
    """Parse a Pascal VOC XML annotation file.

    Returns:
        (img_width, img_height, list of (class_id, cx, cy, w, h) in YOLO format)
        Coordinates are normalized to [0, 1].
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    if img_w == 0 or img_h == 0:
        raise ValueError(f"Invalid image size in {xml_path}: {img_w}x{img_h}")

    objects = []
    for obj in root.findall("object"):
        class_name = obj.find("name").text.strip()

        if class_name not in CLASS_MAP:
            continue

        class_id = CLASS_MAP[class_name]
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Clamp to image bounds
        xmin = max(0, min(xmin, img_w))
        ymin = max(0, min(ymin, img_h))
        xmax = max(0, min(xmax, img_w))
        ymax = max(0, min(ymax, img_h))

        # Skip degenerate boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        # Convert to YOLO format (normalized center x, center y, width, height)
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        objects.append((class_id, cx, cy, w, h))

    return img_w, img_h, objects


def write_yolo_label(label_path: Path, objects: List[Tuple[int, float, float, float, float]]) -> None:
    """Write a YOLO-format label file.

    If objects is empty, writes an empty file (negative / clean-road example).
    """
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w") as f:
        for class_id, cx, cy, w, h in objects:
            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def convert_voc_dir_to_yolo(
    xml_dir: Path,
    output_label_dir: Path,
    verbose: bool = False,
) -> dict:
    """Convert all VOC XML files in a directory to YOLO .txt labels.

    Returns:
        dict with conversion statistics.
    """
    xml_files = sorted(xml_dir.glob("*.xml"))
    stats = {
        "total": len(xml_files),
        "with_objects": 0,
        "empty": 0,
        "skipped": 0,
        "class_counts": {name: 0 for name in CLASS_MAP},
    }

    for xml_path in xml_files:
        try:
            img_w, img_h, objects = parse_voc_xml(xml_path)
        except Exception as e:
            if verbose:
                print(f"  Skipping {xml_path.name}: {e}")
            stats["skipped"] += 1
            continue

        label_name = xml_path.stem + ".txt"
        label_path = output_label_dir / label_name
        write_yolo_label(label_path, objects)

        if objects:
            stats["with_objects"] += 1
            for class_id, *_ in objects:
                # Reverse lookup class name from id
                for name, cid in CLASS_MAP.items():
                    if cid == class_id:
                        stats["class_counts"][name] += 1
                        break
        else:
            stats["empty"] += 1

    return stats
