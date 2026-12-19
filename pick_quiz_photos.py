"""
pick_quiz_photos.py - pick a few random photos from every category for the friends quiz.

    python pick_quiz_photos.py "C:\\Users\\tamir\\Downloads\\spheres2027_v1.0_dataset\\images"

Creates quiz_photos.zip: photos renamed q01.jpg, q02.jpg, ... (the name does not give the answer away),
shrunk for the web, plus answers.csv with the right category of each photo. Upload the zip to Claude.
"""
import io
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

PHOTOS_PER_CATEGORY = 2   # how many photos from each category
LONG_SIDE = 800           # size in pixels
SEED = 1                  # change it to get a different random pick

if len(sys.argv) != 2:
    sys.exit('usage: python pick_quiz_photos.py "<images folder>"')
root = Path(sys.argv[1])
rng = random.Random(SEED)

picked = []
for category in sorted(p for p in root.iterdir() if p.is_dir()):
    photos = sorted(p for p in category.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    picked += [(category.name, p) for p in rng.sample(photos, min(PHOTOS_PER_CATEGORY, len(photos)))]
rng.shuffle(picked)                                        # mix the categories

answers = ["question,category,original_file"]
with zipfile.ZipFile("quiz_photos.zip", "w") as z:
    for number, (category, path) in enumerate(picked, start=1):
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")   # upright, as photographed
        img.thumbnail((LONG_SIDE, LONG_SIDE))
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=85)
        z.writestr(f"q{number:02d}.jpg", buffer.getvalue())
        answers.append(f"q{number:02d},{category},{path.name}")
    z.writestr("answers.csv", "\n".join(answers) + "\n")
print(f"{len(picked)} photos from {len(set(c for c, _ in picked))} categories -> quiz_photos.zip")
