import argparse
import random
import shutil
from pathlib import Path
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("--per-class", type=int, default=100)
parser.add_argument("--size", type=int, default=224)
args = parser.parse_args()

source = Path(args.source)
target = Path("data")
if target.exists():
    shutil.rmtree(target)
target.mkdir()

random.seed(42)
total = 0
for folder in sorted(p for p in source.iterdir() if p.is_dir()):
    files = [f for f in folder.rglob("*") if f.suffix.lower() in EXT]
    if not files:
        continue
    random.shuffle(files)
    out = target / folder.name.strip().lower().replace(" ", "_")
    out.mkdir()
    for i, f in enumerate(files[: args.per_class]):
        img = Image.open(f).convert("RGB")
        img.thumbnail((args.size, args.size))
        img.save(out / f"{i:04d}.jpg", quality=85)
        total += 1
    print(folder.name, min(len(files), args.per_class))

size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1024 / 1024
print(f"images: {total}  size: {size:.1f} MB")
