"""
check_dataset.py - check that the dataset is read correctly, and that the split has NO leakage.
Runs no model. Run it before step 1 whenever the dataset or the split settings change.

    python check_dataset.py "C:\\path\\to\\dataset"

Prints: images, categories, physical objects, left-out categories, the train/test split and the k-fold,
and confirms that no physical object is on both sides of any split.
"""
import sys

import common

if len(sys.argv) != 2:
    sys.exit('usage: python check_dataset.py "<dataset folder>"')

df = common.load_dataset(sys.argv[1])
photos_per_object = df.groupby("object_id").size()
print("\n=== Dataset ===")
print(f"images:      {len(df)}")
print(f"categories:  {df.label.nunique()}")
print(f"objects:     {df.object_id.nunique()}  (photos per object: min {photos_per_object.min()}, "
      f"median {int(photos_per_object.median())}, max {photos_per_object.max()})")
print(f"example object ids: {list(df.object_id.drop_duplicates().head(3))}")

print("\n=== Photos and objects per category ===")
print(df.groupby("label").agg(photos=("path", "size"), objects=("object_id", "nunique"))
      .sort_values("objects").to_string())

data, left_out, train_rows, test_rows, folds = common.prepare_experiment_data(df)
print(f"\n=== Used in the experiments (categories with >= {common.MIN_OBJECTS_PER_CLASS} objects) ===")
print(f"categories: {data.label.nunique()}   left out: {sorted(left_out.label.unique())}")
split = data.loc[train_rows].groupby("label").object_id.nunique().rename("train objects").to_frame()
split["test objects"] = data.loc[test_rows].groupby("label").object_id.nunique()
print(split.fillna(0).astype(int).to_string())
print(f"\ntrain: {len(train_rows)} photos | test: {len(test_rows)} photos | {len(folds)} folds inside train")

# The split functions already stop with an error if any object is on both sides; this states it plainly.
shared = set(data.loc[train_rows, "object_id"]) & set(data.loc[test_rows, "object_id"])
print("\n=== Leakage check ===")
print(f"physical objects in BOTH train and test: {len(shared)}")
print("OK - no leakage." if not shared and photos_per_object.max() > 1 else
      "PROBLEM - object information missing or shared objects: do not trust the results.")
