"""Extract user-provided data.zip without cached copies or duplicate 'combined' corpus.

Usage: python prepare_datasets.py "C:/path/to/data.zip"
This script does NOT download any dataset or verify redistribution rights.
"""
import argparse
from pathlib import Path
import zipfile

TARGET_ROOT = Path(__file__).resolve().parent / "data"
ALLOWED_CATEGORIES = {"car_diagnostics", "hf_engine", "PetrolClean"}

def unpack(archive: Path):
    TARGET_ROOT.mkdir(exist_ok=True)
    total = 0
    counts = {}
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            parts = item.filename.replace("\\", "/").split("/")
            # Accept data.zip or IMCS3010Project(1).zip root layouts
            if parts[0] != "data":
                if len(parts) < 3 or parts[1] != "data":
                    continue
                parts = parts[1:]
            if len(parts) < 3 or parts[1] not in ALLOWED_CATEGORIES:
                continue
            if any(p in {"..", ".cache", "__pycache__", "combined"} for p in parts):
                continue
            if Path(parts[-1]).suffix.lower() not in {".wav", ".flac", ".ogg", ".mp3", ".m4a"}:
                continue
            dest = TARGET_ROOT.joinpath(*parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Only extract selected audio; protect against path traversal
            if not dest.resolve().is_relative_to(TARGET_ROOT.resolve()):
                raise ValueError("Unsafe path in ZIP")
            with z.open(item) as source, dest.open("wb") as out:
                import shutil
                shutil.copyfileobj(source, out)
            counts[parts[1]] = counts.get(parts[1], 0) + 1
            total += 1
    print(f"Extracted {total} audio clips to {TARGET_ROOT}")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    if not total:
        raise SystemExit("No matching audio found. Check ZIP folder layout.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_file", type=Path, help="Local ZIP containing data/ folder")
    args = parser.parse_args()
    unpack(args.zip_file)
