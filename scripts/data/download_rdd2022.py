"""Download RDD2022 from FigShare and extract only the countries we use.

Usage:
    python scripts/data/download_rdd2022.py --output_dir data/raw --skip_norway
    python scripts/data/download_rdd2022.py --archive /content/drive/MyDrive/RDD2022_released_through_CRDDC2022.zip

The old per-country S3 links (bigdatacup.s3...) now return 403, so this uses
the official FigShare copy (article 21431547): one ~13 GB zip with every
country. Only the countries we need are extracted, then the archive is deleted
(unless --keep_archive).

Disk: peak use is about 2x the archive (~27 GB) while the nested zip is
unpacked. A standard Colab runtime has enough.

Each country ends up in <output_dir>/<Country>/ with a .done marker, so
re-running skips finished countries. The download resumes if interrupted.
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

FIGSHARE_ARTICLE = 21431547
FIGSHARE_API = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}/files"
ALL_COUNTRIES = ["Japan", "India", "Czech", "Norway", "United_States",
                 "China_MotorBike", "China_Drone"]


# ── download ──────────────────────────────────────────────────────────────
def figshare_archive():
    """Return (name, size, url) of the main RDD2022 zip on FigShare."""
    r = requests.get(FIGSHARE_API, timeout=60)
    r.raise_for_status()
    files = r.json()
    print("FigShare files:")
    for f in files:
        print(f"  {f['name']:50s} {f['size'] / 1e9:6.2f} GB")
    zips = [f for f in files if f["name"].lower().endswith(".zip")]
    if not zips:
        raise SystemExit("No zip found on FigShare. Download it by hand and pass --archive.")
    f = max(zips, key=lambda f: f["size"])
    return f["name"], f["size"], f["download_url"]


def download(url: str, dest: Path, expected_size: int) -> None:
    """Resumable streaming download."""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
        if have and r.status_code != 206:  # server ignored Range; start over
            have = 0
            part.unlink()
        r.raise_for_status()
        with open(part, "ab") as f, tqdm(total=expected_size, initial=have, unit="B",
                                         unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 22):
                f.write(chunk)
                bar.update(len(chunk))
    if expected_size and part.stat().st_size != expected_size:
        raise SystemExit(f"Download incomplete ({part.stat().st_size} of {expected_size} bytes). "
                         "Run the same command again to resume.")
    part.rename(dest)


# ── selective extraction ──────────────────────────────────────────────────
def country_in(path: str):
    """Which country a path belongs to, or None. China_Drone/China_MotorBike checked first."""
    low = path.lower().replace("-", "_")
    for c in sorted(ALL_COUNTRIES, key=len, reverse=True):
        if c.lower() in low:
            return c
    return None


def extract_selected(zip_path: Path, dest: Path, wanted: set, depth: int = 0) -> None:
    """Extract members that belong to a wanted country (or to no country, e.g. a
    container zip). Nested zips are unpacked recursively and then deleted."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist()
                   if not m.is_dir() and country_in(m.filename) in wanted | {None}]
        for m in tqdm(members, desc=f"{'  ' * depth}{zip_path.name}", unit="file", leave=False):
            zf.extract(m, dest)
    for inner in sorted(dest.rglob("*.zip")):
        if inner == zip_path:
            continue
        sub = inner.parent / inner.stem
        extract_selected(inner, sub, wanted, depth + 1)
        inner.unlink()


def collect_country(country: str, extract_root: Path, out_dir: Path) -> bool:
    """Move the extracted folder(s) for one country to out_dir/<Country>."""
    target = out_dir / country
    candidates = [d for d in extract_root.rglob("*")
                  if d.is_dir() and country_in(d.name) == country
                  and not any(country_in(p.name) == country for p in d.parents
                              if p != extract_root and extract_root in p.parents)]
    if not candidates:
        return False
    target.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(candidates):
        shutil.move(str(d), str(target / f"part{i}_{d.name}"))
    (target / ".done").touch()
    return True


def main():
    p = argparse.ArgumentParser(description="Download RDD2022 (FigShare)")
    p.add_argument("--output_dir", type=Path, default=DATA_RAW)
    p.add_argument("--countries", nargs="+", default=TRAIN_COUNTRIES + [HOLDOUT_COUNTRY])
    p.add_argument("--skip_norway", action="store_true", help="Leave out Norway (~9.9 GB of the archive)")
    p.add_argument("--archive", type=Path, default=None,
                   help="Use an already downloaded RDD2022 zip instead of downloading")
    p.add_argument("--keep_archive", action="store_true")
    args = p.parse_args()

    wanted = {c for c in args.countries if not (args.skip_norway and c == "Norway")}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    todo = {c for c in wanted if not (out / c / ".done").exists()}
    if not todo:
        print("All requested countries already extracted.")
        return
    print(f"Need: {', '.join(sorted(todo))}")

    if args.archive:
        archive = args.archive
    else:
        name, size, url = figshare_archive()
        archive = out / "_archive" / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists() and archive.stat().st_size == size:
            print(f"[skip] {name} already downloaded")
        else:
            print(f"[download] {name} ({size / 1e9:.1f} GB)")
            download(url, archive, size)

    if not zipfile.is_zipfile(archive):
        raise SystemExit(f"{archive} is not a zip (an error page?). Delete it and retry.")

    extract_root = out / "_extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    print("[extract] selected countries only (this takes a while)")
    extract_selected(archive, extract_root, todo)

    for c in sorted(todo):
        ok = collect_country(c, extract_root, out)
        print(f"  {c:16s} {'ok' if ok else 'NOT FOUND in archive'}")
    shutil.rmtree(extract_root, ignore_errors=True)
    if not args.archive and not args.keep_archive:
        archive.unlink()

    missing = [c for c in todo if not (out / c / ".done").exists()]
    if missing:
        raise SystemExit(f"Missing after extraction: {missing}. Check the archive layout.")
    print("\nDone. Next: python scripts/data/voc_to_yolo.py")


if __name__ == "__main__":
    main()
