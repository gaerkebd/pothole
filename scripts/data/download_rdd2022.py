"""Download and extract the RDD2022 per-country archives.

Usage:
    python scripts/data/download_rdd2022.py --output_dir data/raw
    python scripts/data/download_rdd2022.py --output_dir data/raw --countries Japan India Czech China_MotorBike United_States

Norway is ~9.9 GB (the other five together are ~2.4 GB). Leave it out with
--skip_norway when time or disk is tight.

Each country is extracted to <output_dir>/<Country>/ and marked with a
.done file, so re-running skips anything already finished.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.constants import DATA_RAW, HOLDOUT_COUNTRY, TRAIN_COUNTRIES

BASE_URL = (
    "https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/"
    "Country_Specific_Data_CRDDC2022/RDD2022_{country}.zip"
)


def download(url: str, dest: Path) -> None:
    """Stream a file to disk with a progress bar. Writes to .part, then renames."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def main():
    p = argparse.ArgumentParser(description="Download RDD2022 country archives")
    p.add_argument("--output_dir", type=Path, default=DATA_RAW)
    p.add_argument(
        "--countries",
        nargs="+",
        default=TRAIN_COUNTRIES + [HOLDOUT_COUNTRY],
        help="Country names as used in the archive names",
    )
    p.add_argument("--skip_norway", action="store_true", help="Leave out Norway (~9.9 GB)")
    p.add_argument("--keep_zip", action="store_true", help="Keep the .zip after extracting")
    args = p.parse_args()

    countries = [c for c in args.countries if not (args.skip_norway and c == "Norway")]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for country in countries:
        country_dir = args.output_dir / country
        done = country_dir / ".done"
        if done.exists():
            print(f"[skip] {country} already extracted")
            continue

        zip_path = args.output_dir / f"RDD2022_{country}.zip"
        if not zip_path.exists():
            print(f"[download] {country}")
            download(BASE_URL.format(country=country), zip_path)

        print(f"[extract] {country}")
        if country_dir.exists():
            shutil.rmtree(country_dir)  # partial extract from an earlier run
        country_dir.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(country_dir)

        # Some archives contain nested zips (e.g. train.zip / test.zip)
        for inner in list(country_dir.rglob("*.zip")):
            with zipfile.ZipFile(inner) as zf:
                zf.extractall(inner.parent)
            inner.unlink()

        done.touch()
        if not args.keep_zip:
            zip_path.unlink()

    print("\nDone. Next: python scripts/data/voc_to_yolo.py")


if __name__ == "__main__":
    main()
