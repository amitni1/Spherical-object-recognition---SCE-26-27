"""
check_photos.py - בדיקת התמונות של סטודנט לפני העלאה ל-Moodle.

מבנה תיקייה צפוי (תיקייה אחת לכל סטודנט):

    my_photos/
        orange/                 <- קטגוריה (שם באנגלית, אותיות קטנות)
            orange_01/          <- עצם פיזי אחד = תת-תיקייה אחת
                IMG_1234.jpg
                ...
            orange_02/
        basketball/
            basketball_01/
            ...

שימוש:
    python check_photos.py my_photos               # בדיקה בלבד
    python check_photos.py my_photos --zip out/    # בדיקה + zip לכל קטגוריה (קובץ לכל תיבת הגשה)

הסקריפט לא משנה את התמונות. שגיאות (ERROR) חייבים לתקן; אזהרות (WARN) צריך לבדוק בעיניים.
"""
import argparse
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps, ExifTags

# ---- כללי הפרוטוקול (מתוך מסמך הפרויקט) ----
IMG_PER_OBJECT = (5, 10)        # 5 עד 10 תמונות לכל עצם
OBJECTS_PER_STUDENT = (5, 7)    # 5-7 עצמים פיזיים שונים לסטודנט
IMG_PER_STUDENT = (40, 60)      # 40-60 תמונות לסטודנט
MIN_SIDE = 1000                 # רזולוציה נמוכה מזה = כנראה חיתוך / צילום מסך / הורדה
DARK_MEAN = 30                  # בהירות ממוצעת (0-255) מתחת לזה = כנראה חשוך מדי
DUP_DIST = 4                    # מרחק Hamming ב-dHash: מתחת לזה = כמעט אותה תמונה
ALLOWED_EXT = {".jpg", ".jpeg"}
EDITOR_WORDS = ("photoshop", "lightroom", "snapseed", "gimp", "picsart", "vsco",
                "canva", "facetune", "instagram", "screenshot")

TAGS = {v: k for k, v in ExifTags.TAGS.items()}


def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def check_image(path, problems):
    ext = path.suffix.lower()
    if ext in {".heic", ".heif"}:
        problems.append(("ERROR", path, "HEIC - יש לצלם כ-JPEG (באייפון: Most Compatible)"))
        return None
    if ext not in ALLOWED_EXT:
        problems.append(("ERROR", path, f"סיומת {ext} - מותר רק JPEG מקורי מהמצלמה"))
        return None
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:  # noqa: BLE001
        problems.append(("ERROR", path, f"לא ניתן לפתוח: {e}"))
        return None
    if img.format != "JPEG":
        problems.append(("ERROR", path, f"הקובץ הוא {img.format} ולא JPEG (שינוי סיומת לא מספיק)"))

    exif = img.getexif()
    if not exif or (TAGS["Make"] not in exif and TAGS["Model"] not in exif):
        problems.append(("WARN", path, "אין EXIF של מצלמה - צילום מסך / תמונה מהאינטרנט / עריכה?"))
    software = str(exif.get(TAGS["Software"], "")).lower() if exif else ""
    if any(w in software for w in EDITOR_WORDS):
        problems.append(("WARN", path, f"נערך בתוכנה: {software}"))

    if min(img.size) < MIN_SIDE:
        problems.append(("WARN", path, f"רזולוציה נמוכה {img.size} - חיתוך או הקטנה?"))

    small = ImageOps.exif_transpose(img).copy()
    small.thumbnail((256, 256))
    mean = sum(small.convert("L").getdata()) / (small.width * small.height)
    if mean < DARK_MEAN:
        problems.append(("WARN", path, f"חשוך מאוד (בהירות ממוצעת {mean:.0f}) - האם העצם מזוהה?"))
    # hash של התמונה ושל הסיבובים שלה, כדי לתפוס עותקים מסובבים
    return [dhash(small.rotate(a, expand=True)) for a in (0, 90, 180, 270)] + [dhash(ImageOps.mirror(small))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="תיקיית התמונות של הסטודנט")
    ap.add_argument("--zip", type=Path, default=None, help="תיקיית יעד לקבצי zip (אחד לכל קטגוריה)")
    args = ap.parse_args()

    root = args.root
    problems = []
    categories = sorted(p for p in root.iterdir() if p.is_dir())
    if not categories:
        sys.exit(f"לא נמצאו תיקיות קטגוריה בתוך {root}")

    hashes = []          # (hash list, path, object)
    n_img_total, n_obj_total = 0, 0
    summary = defaultdict(dict)

    for cat in categories:
        loose = [f for f in cat.iterdir() if f.is_file() and not f.name.startswith(".")]
        if loose:
            problems.append(("ERROR", cat, f"{len(loose)} קבצים ישירות בתיקיית הקטגוריה - כל עצם בתת-תיקייה משלו"))
        if cat.name != cat.name.lower() or " " in cat.name:
            problems.append(("WARN", cat, "מומלץ שם קטגוריה באנגלית, אותיות קטנות, בלי רווחים"))
        objects = sorted(p for p in cat.iterdir() if p.is_dir())
        for obj in objects:
            files = sorted(f for f in obj.rglob("*") if f.is_file() and not f.name.startswith("."))
            imgs = 0
            for f in files:
                h = check_image(f, problems)
                if h is not None:
                    imgs += 1
                    hashes.append((h, f, obj))
            lo, hi = IMG_PER_OBJECT
            if not lo <= imgs <= hi:
                problems.append(("ERROR", obj, f"{imgs} תמונות לעצם - צריך {lo}-{hi}"))
            summary[cat.name][obj.name] = imgs
            n_img_total += imgs
            n_obj_total += 1

    # כפילויות: אותה תמונה (או עותק מסובב / משוקף) פעמיים
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            hi_, pi, oi = hashes[i]
            hj, pj, oj = hashes[j]
            if min(hamming(hi_[0], x) for x in hj) <= DUP_DIST:
                where = "באותו עצם" if oi == oj else "בין עצמים שונים! (אותו עצם פעמיים?)"
                problems.append(("WARN", pi, f"כמעט זהה ל-{pj.relative_to(root)} {where}"))

    lo, hi = OBJECTS_PER_STUDENT
    if not lo <= n_obj_total <= hi:
        problems.append(("ERROR", root, f"{n_obj_total} עצמים - צריך {lo}-{hi} לסטודנט"))
    lo, hi = IMG_PER_STUDENT
    if not lo <= n_img_total <= hi:
        problems.append(("ERROR", root, f"{n_img_total} תמונות - צריך {lo}-{hi} לסטודנט"))

    # ---- דוח ----
    print("=" * 60)
    print(f"סיכום: {len(categories)} קטגוריות, {n_obj_total} עצמים, {n_img_total} תמונות")
    for cat, objs in summary.items():
        print(f"  {cat}: " + ", ".join(f"{o}={n}" for o, n in objs.items()))
    print("=" * 60)
    errors = [p for p in problems if p[0] == "ERROR"]
    warns = [p for p in problems if p[0] == "WARN"]
    for level, path, msg in errors + warns:
        rel = path.relative_to(root) if path != root else "."
        print(f"[{level}] {rel}: {msg}")
    print("=" * 60)
    print(f"{len(errors)} שגיאות, {len(warns)} אזהרות")
    print("בדיקה ידנית (לא ניתנת לבדיקה אוטומטית):")
    for line in ("עצם מרכזי אחד, גלוי ב-80% לפחות, תופס 20%-80% מהתמונה",
                 "לכל עצם: 3 מרחקים לפחות (קרוב/בינוני/רחוק) ו-2 זוויות לפחות",
                 "בכל קטגוריה: 2 רקעים ו/או 2 תאורות לפחות",
                 "אין פנים, לוחיות רישוי, מסמכים או מקום שלא רוצים לחשוף",
                 "התיוג נכון: כל תמונה בתיקיית הקטגוריה הנכונה"):
        print("  [ ] " + line)

    if args.zip:
        if errors:
            sys.exit("לא נוצרו קבצי zip - יש לתקן קודם את השגיאות.")
        args.zip.mkdir(parents=True, exist_ok=True)
        for cat in categories:
            zpath = args.zip / f"{cat.name}.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # JPEG כבר דחוס
                for f in sorted(cat.rglob("*")):
                    if f.is_file() and not f.name.startswith("."):
                        z.write(f, f.relative_to(cat))   # <object>/<image>.jpg
            print(f"נוצר {zpath} (להעלות לתיבת ההגשה של הקטגוריה {cat.name})")


if __name__ == "__main__":
    main()
