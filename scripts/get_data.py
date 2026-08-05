"""Download (or verify) the Kaggle "140k Real and Fake Faces" dataset.

    python scripts/get_data.py            # check credentials, then download
    python scripts/get_data.py --verify   # just check what's already on disk

Credentials are looked up in this order:
    1. KAGGLE_USERNAME + KAGGLE_KEY environment variables
    2. $KAGGLE_CONFIG_DIR/kaggle.json
    3. ~/.kaggle/kaggle.json         
    4. ./kaggle.json                 

Manual alternative — download the archive yourself from
https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
and unzip it anywhere under data/. Then run `--verify`, which will find the
real folders wherever they landed and tell you how to fix the path.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SLUG = "xhlulu/140k-real-and-fake-faces"
EXPECTED = DATA_DIR / "real_vs_fake" / "real-vs-fake"
SPLITS = ("train", "valid", "test")
CLASSES = ("real", "fake")


def _read_kaggle_json(path: Path) -> dict | None:
    """Return credentials from a kaggle.json, or None if unusable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and data.get("username") and data.get("key"):
        return {"username": str(data["username"]), "key": str(data["key"])}
    return None


def find_credentials() -> tuple[dict | None, str]:
    """Locate Kaggle credentials. Returns (creds_or_None, human_readable_source)."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return (
            {"username": os.environ["KAGGLE_USERNAME"], "key": os.environ["KAGGLE_KEY"]},
            "KAGGLE_USERNAME / KAGGLE_KEY environment variables",
        )

    candidates: list[Path] = []
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        candidates.append(Path(os.environ["KAGGLE_CONFIG_DIR"]) / "kaggle.json")
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    candidates.append(ROOT / "kaggle.json")

    for path in candidates:
        if path.is_file():
            creds = _read_kaggle_json(path)
            if creds:
                return creds, str(path)
            return None, f"{path} exists but has no 'username'/'key' fields"
    return None, "not found"


def credentials_help() -> str:
    home_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    return f"""
Kaggle credentials were not found.

  1. Go to https://www.kaggle.com/settings  ->  API  ->  "Create New Token".
     Your browser downloads kaggle.json.

  2. Move it to EITHER of these:
       {home_kaggle}
       {ROOT / "kaggle.json"}      (project root, already gitignored)

     On Windows the .kaggle folder usually does not exist yet. In PowerShell:
       mkdir "$env:USERPROFILE\\.kaggle"
       move "$env:USERPROFILE\\Downloads\\kaggle.json" "$env:USERPROFILE\\.kaggle\\"

  3. Re-run: python scripts/get_data.py

  Alternative, no file needed (PowerShell, current session only):
       $env:KAGGLE_USERNAME="your_username"
       $env:KAGGLE_KEY="your_api_key"
"""


def is_valid_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    return all((path / s / c).is_dir() for s in SPLITS for c in CLASSES)


def find_dataset_root(search_dir: Path = DATA_DIR, max_depth: int = 5) -> Path | None:
    if not search_dir.is_dir():
        return None
    if is_valid_root(search_dir):
        return search_dir
    base_depth = len(search_dir.parts)
    for dirpath, dirnames, _ in os.walk(search_dir):
        current = Path(dirpath)
        if len(current.parts) - base_depth >= max_depth:
            dirnames[:] = []
            continue
        if is_valid_root(current):
            return current
    return None


def count_images(root: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        counts: dict[str, int] = {}
        for cls in CLASSES:
            d = root / split / cls
            counts[cls] = sum(1 for _ in d.glob("*.jpg")) if d.is_dir() else 0
        out[split] = counts
    return out


def report_layout(root: Path) -> int:
    counts = count_images(root)
    total = 0
    print(f"\nDataset root: {root}")
    for split, per_class in counts.items():
        n = sum(per_class.values())
        total += n
        print(f"  {split:<6} {per_class}  (total {n:,})")
    print(f"  ALL    {total:,} images")
    if total == 0:
        print("  WARNING: directory tree exists but contains no .jpg files.")
    return total


def verify(quiet: bool = False) -> int:
    found = find_dataset_root()
    if found is None:
        if not quiet:
            print(f"No dataset found under {DATA_DIR}.")
            print("Run `python scripts/get_data.py` to download it.")
        return 1

    total = report_layout(found)
    if found.resolve() != EXPECTED.resolve():
        print(
            f"\nThe data is NOT where the code expects it.\n"
            f"  found:    {found}\n"
            f"  expected: {EXPECTED}\n\n"
            f"Either move it there, or point the scripts at it directly:\n"
            f'  python -m src.train --data-root "{found}"\n'
            f'  python -m src.evaluate --data-root "{found}"'
        )
        return 1
    if total == 0:
        return 1
    print("\nLayout is correct. You can train now:")
    print("  python -m src.train --max-per-class 5000 --epochs 3")
    return 0


def download(creds: dict) -> int:
    if shutil.which("kaggle") is None:
        print("`kaggle` CLI not found. Install it with: pip install kaggle", file=sys.stderr)
        return 1

    env = dict(os.environ)
    env["KAGGLE_USERNAME"] = creds["username"]
    env["KAGGLE_KEY"] = creds["key"]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SLUG} -> {DATA_DIR}")
    print("~4 GB. This takes a while and shows no progress bar for the unzip step.\n")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", SLUG, "-p", str(DATA_DIR), "--unzip"],
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        print(f"\nKaggle download failed (exit {e.returncode}).", file=sys.stderr)
        print(
            "Common causes:\n"
            "  - You have not accepted the dataset's terms. Open the dataset page in a\n"
            "    browser, click Download once, then retry this script.\n"
            "  - The API token was revoked; generate a new one.\n"
            "  - Not enough free disk space (needs ~8 GB during unzip).",
            file=sys.stderr,
        )
        return 1
    return verify()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download or verify the training dataset.")
    ap.add_argument("--verify", action="store_true", help="only check what is already on disk")
    args = ap.parse_args(argv)

    existing = find_dataset_root()
    if existing is not None and not args.verify:
        print("Dataset already present — verifying instead of re-downloading.")
        return verify()
    if args.verify:
        return verify()

    creds, source = find_credentials()
    if creds is None:
        print(f"Credential check: {source}", file=sys.stderr)
        print(credentials_help(), file=sys.stderr)
        return 1
    print(f"Using Kaggle credentials from: {source}")
    return download(creds)


if __name__ == "__main__":
    sys.exit(main())