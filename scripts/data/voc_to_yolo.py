"""Convert every country's RDD2022 *train* annotations (Pascal VOC XML) to YOLO labels.

Usage:
    python scripts/data/voc_to_yolo.py [--raw_dir data/raw] [--verbose]

Only the train portion of each country has annotations; the official test
images are unlabeled and are ignored.

Writes:
    data/processed/labels_all/<Country>/<stem>.txt   one YOLO label file per image
                                                     (empty file = clean road)
    data/processed/index.csv                         country, image path, label path,
                                                     per-class box counts

Classes outside D00/D10/D20/D40 (e.g. D43, D44, Repair) are dropped, as in
src/convert.py. An image whose only boxes are dropped classes becomes a clean
(empty-label) image.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import DATA_PROCESSED, DATA_RAW, EXCLUDED, NUM_CLASSES
from src.convert import parse_voc_xml, write_yolo_label

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def in_train(path: Path) -> bool:
    return "train" in [part.lower() for part in path.parts]


def main():
    p = argparse.ArgumentParser(description="RDD2022 VOC -> YOLO")
    p.add_argument("--raw_dir", type=Path, default=DATA_RAW)
    p.add_argument("--out_dir", type=Path, default=DATA_PROCESSED)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    countries = sorted(
        d.name for d in args.raw_dir.iterdir() if d.is_dir() and d.name not in EXCLUDED
    )
    if not countries:
        sys.exit(f"No country folders in {args.raw_dir}. Run download_rdd2022.py first.")

    rows = []
    for country in countries:
        cdir = args.raw_dir / country
        images = {
            f.stem: f
            for f in cdir.rglob("*")
            if f.suffix.lower() in IMAGE_EXTS and in_train(f)
        }
        xmls = [f for f in cdir.rglob("*.xml") if in_train(f)]
        out_labels = args.out_dir / "labels_all" / country

        stats = Counter()
        cls_counts = Counter()
        for xml_path in sorted(xmls):
            img = images.get(xml_path.stem)
            if img is None:
                stats["no_image"] += 1
                continue
            try:
                _, _, objects = parse_voc_xml(xml_path)
            except Exception as e:  # malformed XML / zero size
                stats["bad_xml"] += 1
                if args.verbose:
                    print(f"  skip {xml_path.name}: {e}")
                continue

            label_path = out_labels / f"{img.stem}.txt"
            write_yolo_label(label_path, objects)
            per_cls = Counter(o[0] for o in objects)
            cls_counts.update(per_cls)
            stats["with_objects" if objects else "empty"] += 1
            rows.append(
                [country, str(img.resolve()), str(label_path.resolve())]
                + [per_cls.get(c, 0) for c in range(NUM_CLASSES)]
            )

        # Train images that have no XML at all are treated as clean road
        xml_stems = {x.stem for x in xmls}
        for stem, img in images.items():
            if stem in xml_stems:
                continue
            label_path = out_labels / f"{stem}.txt"
            write_yolo_label(label_path, [])
            stats["no_xml_clean"] += 1
            rows.append([country, str(img.resolve()), str(label_path.resolve())] + [0] * NUM_CLASSES)

        print(
            f"{country:16s} images={len(images):6d}  with_damage={stats['with_objects']:6d}  "
            f"clean={stats['empty'] + stats['no_xml_clean']:6d}  "
            f"D00={cls_counts[0]} D10={cls_counts[1]} D20={cls_counts[2]} D40={cls_counts[3]}"
            + (f"  (missing image: {stats['no_image']}, bad xml: {stats['bad_xml']})"
               if stats["no_image"] or stats["bad_xml"] else "")
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "index.csv"
    with open(index_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["country", "image", "label", "n_D00", "n_D10", "n_D20", "n_D40"])
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {index_path}")
    print("Next: python scripts/data/build_foreign_split.py")


if __name__ == "__main__":
    main()
