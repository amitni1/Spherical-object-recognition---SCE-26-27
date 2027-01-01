"""Checks every split.csv for leakage. It does not use common.py, so it is an independent check.

Run:   python check_leakage.py "path/to/results folder"

It searches the folder (and its sub-folders) for split.csv files and checks each one:
  1. no photo is in both train and test
  2. no physical object is in both train and test (object number read from the file name)
  3. no physical object is in two different validation folds
  4. test photos are never in a validation fold
  5. no identical image file is in both train and test (only if the photos are on this PC)
"""
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check(split_file):
    d = pd.read_csv(split_file)
    d["photo"] = d.path.str.replace("\\", "/").str.split("/").str[-1].str.lower()
    d["object"] = d.photo.str.extract(r"^(.+_o\d+)_\d+\.\w+$", expand=False)
    problems = []
    if d.object.isna().any():
        problems.append(f"{d.object.isna().sum()} photo names have no object number, e.g. {d.photo[d.object.isna()].iloc[0]}")
    train, test = d[d.set == "train"], d[d.set == "test"]
    if len(train) == 0 or len(test) == 0 or len(train) + len(test) != len(d):
        problems.append("the train/test column is not complete")

    shared = set(train.photo) & set(test.photo)
    if shared:
        problems.append(f"{len(shared)} photos are in train AND test: {sorted(shared)[:5]}")
    shared = set(train.object.dropna()) & set(test.object.dropna())
    if shared:
        problems.append(f"{len(shared)} objects are in train AND test: {sorted(shared)[:5]}")
    folds = train.groupby("object").dev_fold.nunique()
    if (folds > 1).any():
        problems.append(f"{(folds > 1).sum()} objects are in more than one validation fold")
    if (test.dev_fold != -1).any():
        problems.append("some test photos are in a validation fold")

    on_disk = d.path.map(lambda p: Path(p).is_file())
    if on_disk.all():
        d["hash"] = d.path.map(file_hash)
        shared = set(d.hash[d.set == "train"]) & set(d.hash[d.set == "test"])
        if shared:
            names = d.photo[d.hash.isin(shared)].tolist()
            problems.append(f"{len(shared)} identical image files are in train AND test: {names[:6]}")
        files = "identical files checked"
    else:
        files = "identical files NOT checked (photos are not on this PC)"
    info = f"train {len(train)} photos / {train.object.nunique()} objects, test {len(test)} photos / {test.object.nunique()} objects, {files}"
    return problems, info


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Give the results folder:  python check_leakage.py "path/to/results folder"')
    files = sorted(f for folder in sys.argv[1:] for f in Path(folder).rglob("split.csv"))
    if not files:
        raise SystemExit("No split.csv found in that folder")
    bad = 0
    for f in files:
        problems, info = check(f)
        bad += bool(problems)
        print(f"{'LEAKAGE / PROBLEM' if problems else 'OK'}  {f.parent.name}: {info}")
        for p in problems:
            print(f"      - {p}")
    print(f"\n{len(files)} splits checked, {bad} with a problem")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
