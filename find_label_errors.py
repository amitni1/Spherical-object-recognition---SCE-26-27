"""
find_label_errors.py - optional part: find possible problems in the dataset (wrong label, duplicates).

Uses the embeddings saved by extract_embeddings.py (original photos only). Run after step 1:
    python find_label_errors.py dinov2_vitb14 convnext_base_22k        (one or more model keys)

Three signals, averaged over the given models:
  1. kNN disagreement - most nearest neighbours (from OTHER objects only) have another label;
  2. confident out-of-fold mistakes - a classifier trained on other objects (grouped 5-fold) predicts
     a different label with high confidence;
  3. near-duplicates across different objects - the same photo / object uploaded twice.

Output in workspace/label_errors/:
  suspects.csv          ranked list - LOOK at every photo and fill the 'verdict' column by hand
  suspect_objects.csv   objects where most photos look like another category (whole object mislabeled?)
  duplicates.csv        near-identical photos from different objects
  suspects_gallery_*.png
Submit only problems you confirmed with your own eyes.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

# =====================================================================================================
# SETTINGS
# =====================================================================================================
K_NEIGHBOURS = 10            # neighbours checked for signal 1
DUPLICATE_MIN_COSINE = 0.97  # minimum similarity for "near duplicate" (raised automatically per model)
MAX_DUPLICATE_PAIRS = 200
TOP_SUSPECTS = 60            # photos shown in the galleries


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="model keys whose embeddings to use")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = common.work_dir(args.smoke) / "label_errors"
    out.mkdir(parents=True, exist_ok=True)

    index = common.load_index(args.smoke)
    data, _ = common.keep_classes_with_enough_objects(index)        # categories with >= 2 objects
    rows = data.index.values
    paths, labels, objects = data.path.to_numpy(dtype=str), data.label.to_numpy(dtype=str), data.object_id.to_numpy(dtype=str)
    classes = np.unique(labels)
    n = len(rows)
    knn_disagreement, oof_margin, oof_pred, knn_majority, duplicates = [], [], [], [], []

    for model_key in args.models:
        emb, _ = common.load_embeddings(model_key, args.smoke)
        X = unit(emb["original"][rows])
        sim = X @ X.T
        same_object = objects[:, None] == objects[None, :]

        # 1. neighbours from OTHER objects
        neighbours = np.argsort(-np.where(same_object, -np.inf, sim), axis=1)[:, :K_NEIGHBOURS]
        knn_disagreement.append((labels[neighbours] != labels[:, None]).mean(1))
        knn_majority.append([pd.Series(r).mode()[0] for r in labels[neighbours]])

        # 2. out-of-fold predictions, grouped by object
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=common.SEED)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        proba = cross_val_predict(clf, X, labels, groups=objects, cv=cv, method="predict_proba")
        given = proba[np.arange(n), np.searchsorted(classes, labels)]
        oof_margin.append(proba.max(1) - given)
        oof_pred.append(classes[proba.argmax(1)])

        # 3. near duplicates between different objects (threshold relative to same-object similarity)
        upper = np.triu_indices(n, 1)
        within = sim[upper][same_object[upper]]
        threshold = max(DUPLICATE_MIN_COSINE, np.quantile(within, 0.99)) if len(within) else DUPLICATE_MIN_COSINE
        mask = (sim[upper] > threshold) & ~same_object[upper]
        if mask.sum() > MAX_DUPLICATE_PAIRS:
            mask &= sim[upper] >= np.sort(sim[upper][mask])[-MAX_DUPLICATE_PAIRS]
        for i, j in zip(upper[0][mask], upper[1][mask]):
            duplicates.append(dict(model=model_key, photo_1=paths[i], object_1=objects[i], label_1=labels[i],
                                   photo_2=paths[j], object_2=objects[j], label_2=labels[j], cosine=sim[i, j]))

    table = pd.DataFrame(dict(path=paths, label=labels, object_id=objects,
                              knn_disagreement=np.mean(knn_disagreement, 0), knn_majority_label=knn_majority[-1],
                              oof_margin=np.mean(oof_margin, 0), looks_like=oof_pred[-1]))
    table["suspicion"] = 0.5 * table.knn_disagreement + 0.5 * table.oof_margin.clip(0, 1)
    table["verdict"] = ""     # fill by hand: wrong_label / not_spherical / duplicate / bad_quality / ok
    table = table.sort_values("suspicion", ascending=False)
    table.head(TOP_SUSPECTS * 3).to_csv(out / "suspects.csv", index=False)

    objs = table.groupby("object_id").agg(label=("label", "first"), photos=("path", "size"),
                                          mean_suspicion=("suspicion", "mean"),
                                          looks_like=("looks_like", lambda s: s.mode()[0]))
    objs[objs.looks_like != objs.label].sort_values("mean_suspicion", ascending=False).to_csv(out / "suspect_objects.csv")
    if duplicates:
        pd.DataFrame(duplicates).sort_values("cosine", ascending=False).drop_duplicates(
            ["photo_1", "photo_2"]).to_csv(out / "duplicates.csv", index=False)

    top = table.head(TOP_SUSPECTS)
    for page, start in enumerate(range(0, len(top), 30), start=1):
        chunk = top.iloc[start:start + 30]
        nrow = int(np.ceil(len(chunk) / 6))
        fig, axes = plt.subplots(nrow, 6, figsize=(14.4, 2.9 * nrow))
        axes = np.atleast_2d(axes)
        for a in axes.ravel():
            a.axis("off")
        for k, (a, (_, r)) in enumerate(zip(axes.ravel(), chunk.iterrows())):
            a.imshow(common.square_thumbnail(r.path))
            a.set_title(f"#{start + k + 1} label: {r.label}\nlooks like: {r.looks_like}\nscore={r.suspicion:.2f}",
                        fontsize=7, color="red")
        fig.tight_layout()
        fig.savefig(out / f"suspects_gallery_{page}.png", dpi=110)
        plt.close(fig)
    common.log(f"{(objs.looks_like != objs.label).sum()} suspicious objects, {len(duplicates)} duplicate pairs. "
               f"See {out.resolve()}")


if __name__ == "__main__":
    main()
