"""
common.py - settings and helper functions shared by every step of the project.

You do not run this file. It is imported by:
    extract_embeddings.py   step 1: dataset, augmentations, embeddings of every model (done once)
    part_a.py               step 2: Part A experiments (supervised models)
    part_b.py               step 3: Part B experiments (self-supervised / contrastive models)
    analysis.py             step 4: graphs and tables that analyse and compare both parts

Everything that must be IDENTICAL in Part A and Part B lives here (which images are in the test set,
how many folds, which classifiers and which hyperparameters are tried), so the two parts are compared
fairly. The settings block right below is the place to change them.
"""
import json
import os
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*n_jobs value.*")
warnings.filterwarnings("ignore", message=".*least populated class.*")   # tiny classes in k-fold: expected

# =====================================================================================================
# SETTINGS - shared by all steps. Change them here, not inside the functions.
# =====================================================================================================

# ---- folders -----------------------------------------------------------------------------------------
DATA_DIR = Path("C:\\Users\\tamir\\Documents\\SCE documents\\Deep learning\\spheres2027_v1.1_dataset")            # dataset folder; every script also accepts --data "C:\...\dataset"
WORK_DIR = Path("workspace")       # all generated files go here (embeddings, results, plots)
                                   # --smoke runs use "workspace_smoke" so they never mix with real results

# ---- dataset -----------------------------------------------------------------------------------------
IMAGE_COLUMN = "crop_file"              # only used when the dataset has a metadata CSV:
                                   # "file" = the full photo, "crop_file" = the dataset's ready-made crop
MIN_OBJECTS_PER_CLASS = 2          # a category needs at least this many PHYSICAL objects to be used.
                                   # With 1 object all its photos fall on one side of the split, so the
                                   # category could never be both trained and tested -> it is left out.

# ---- train / test split and k-fold -------------------------------------------------------------------
SEED = 42                          # one seed for everything random -> runs are repeatable
SPLIT_SEED = 7                     # Control train-test split content
TEST_FRACTION = 0.2                # share of each category's physical objects that go to the TEST set
K_FOLDS = 5                        # k of the k-fold cross-validation inside the TRAIN set, used to choose
                                   # hyperparameters (each fold: "fit" part to train, "dev" part to score)

# ---- image preprocessing -----------------------------------------------------------------------------
PRE_RESIZE = 512                   # phone photos are huge: the short side is shrunk to 512 px once,
                                   # before augmentation and before each model's own resize/normalisation

# ---- models ------------------------------------------------------------------------------------------
# Every model that can be used. Each one is FROZEN (no fine-tuning): it only turns images into embeddings.
#   part         "A" = supervised pretraining (labels), "B" = self-supervised / contrastive (no labels)
#   timm_name    exact model name + weights tag in the timm library (write it in the presentation)
#   img_size     optional input size in pixels (default: the model's own); must be a multiple of the patch
#   weights_url  optional: official checkpoint that is not on timm (MoCo v3); ckpt_prefix = its key prefix
#   pretraining, source: documentation only (copied into the result tables)
MODELS = {
    # ---------------- Part A: supervised (trained with labels) ----------------
    "resnet50": dict(part="A", timm_name="resnet50.a1_in1k",
                     pretraining="supervised, ImageNet-1k", source="timm / huggingface.co/timm"),
    "efficientnet_b0": dict(part="A", timm_name="efficientnet_b0.ra_in1k",
                            pretraining="supervised, ImageNet-1k", source="timm / huggingface.co/timm"),
    "convnext_tiny": dict(part="A", timm_name="convnext_tiny.fb_in1k",
                          pretraining="supervised, ImageNet-1k", source="timm / huggingface.co/timm"),
    "convnext_base_22k": dict(part="A", timm_name="convnext_base.fb_in22k_ft_in1k",
                              pretraining="supervised, ImageNet-22k -> 1k", source="timm / huggingface.co/timm"),
    "swin_base_22k": dict(part="A", timm_name="swin_base_patch4_window7_224.ms_in22k_ft_in1k",
                          pretraining="supervised, ImageNet-22k -> 1k",
                          source="timm / huggingface.co/timm (Microsoft Swin)"),
    "vit_b16": dict(part="A", timm_name="vit_base_patch16_224.augreg2_in21k_ft_in1k",
                    pretraining="supervised, ImageNet-21k -> 1k", source="timm / huggingface.co/timm"),
    # ---------------- Part B: self-supervised / contrastive (trained without labels) ----------------
    "dino_vits16": dict(part="B", timm_name="vit_small_patch16_224.dino",
                        pretraining="self-supervised (self-distillation), ImageNet-1k without labels",
                        source="timm / huggingface.co/timm (Meta DINO)"),
    "dinov2_vits14": dict(part="B", timm_name="vit_small_patch14_dinov2.lvd142m", img_size=224,
                          pretraining="self-supervised (self-distillation), LVD-142M",
                          source="timm / huggingface.co/timm (Meta DINOv2)"),
    "dinov2_vitb14": dict(part="B", timm_name="vit_base_patch14_dinov2.lvd142m", img_size=224,
                          pretraining="self-supervised (self-distillation), LVD-142M",
                          source="timm / huggingface.co/timm (Meta DINOv2)"),
    "dinov2_vitb14_reg": dict(part="B", timm_name="vit_base_patch14_reg4_dinov2.lvd142m", img_size=224,
                              pretraining="self-supervised (self-distillation), LVD-142M, with registers",
                              source="timm / huggingface.co/timm (Meta DINOv2)"),
    "dinov2_vitl14": dict(part="B", timm_name="vit_large_patch14_dinov2.lvd142m", img_size=224,
                          pretraining="self-supervised (self-distillation), LVD-142M",
                          source="timm / huggingface.co/timm (Meta DINOv2)"),
    # MoCo v3 has no timm tag: Meta's official checkpoint is loaded into a plain timm ResNet-50
    # (same layer names). Only the backbone is kept; the projection / prediction heads are dropped.
    "mocov3_resnet50": dict(part="B", timm_name="resnet50",
                            weights_url="https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar",
                            ckpt_prefix="module.base_encoder.",
                            pretraining="contrastive (momentum encoder), ImageNet-1k without labels, 1000 epochs",
                            source="github.com/facebookresearch/moco-v3"),
}

# Which models each part uses (keys of MODELS). Comment a line out with # to skip a model.
MODELS_PART_A = [
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "convnext_base_22k",
    "swin_base_22k",
    # "vit_b16",
]
MODELS_PART_B = [
    "dino_vits16",
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitb14_reg",
    "dinov2_vitl14",
    "mocov3_resnet50",
]

# ---- augmentations (applied to TRAIN images only - see extract_embeddings.py) ------------------------
# Each name creates ONE extra photo per original photo. The "expanded" training set = original + all of these.
AUGMENTATIONS = [
    "mirror",              # horizontal mirror image
    "rotate90",            # rotation by 90 degrees (left or right, chosen at random per photo)
    "rgb_shift",           # every RGB channel shifted by its own random offset
    "gaussian_blur",       # Gaussian blur
    "random_crop_scale",   # random crop of part of the photo, scaled back to the original size
]
AUG_SETTINGS = dict(
    rgb_shift_max=30,               # each channel moves by a random value in [-30, +30] (out of 0..255)
    blur_radius=(1.0, 3.0),         # Gaussian blur radius in pixels (on the 512-px image), random in range
    crop_area=(0.5, 1.0),           # random crop keeps 50%-100% of the photo's area
    crop_aspect=(3 / 4, 4 / 3),     # ... with a width/height ratio in this range
)

# ---- classifiers and their hyperparameter grids --------------------------------------------------------
# The same classifiers run on top of every model's embeddings. For each one, every combination in its
# grid is scored with K_FOLDS-fold cross-validation on the train set; the best one is refit on the whole
# train set and tested once on the test set. Smaller grids = faster runs.
CLASSIFIERS = ["knn", "logreg", "svm_rbf", "rf", "linear_head", "mlp_head"]
PARAM_GRIDS = {
    "knn":         {"n_neighbors": [1, 5, 10]},                 # neighbours that vote (cosine distance)
    "logreg":      {"C": [0.01, 0.1, 1.0]},                     # inverse regularisation strength
    "svm_rbf":     {"C": [1.0, 10.0, 100.0]},                   # SVM with RBF kernel, gamma="scale"
    "rf":          {"max_features": ["sqrt", "log2"]},          # features tried at each tree split
    "linear_head": {"weight_decay": [1e-4, 1e-2]},              # one new linear layer, cross-entropy
    "mlp_head":    {"hidden": [256, 512]},                      # one hidden layer of this many neurons
}
RF_TREES = 300                     # number of trees in the random forest
HEAD_EPOCHS = 100                  # training epochs of linear_head / mlp_head
N_JOBS = -1                        # CPU cores for cross-validation (-1 = all cores, 1 = no parallelism)

# ---- confusing pairs -----------------------------------------------------------------------------------
# The pairs the course designed to be hard (folder / category names). Replace with the official approved
# list. The pairs each model ACTUALLY confuses most are found automatically and compared with these.
CONFUSING_PAIRS = [
    ("kiwi", "potato"), ("tennis_ball", "green_apple"), ("ping_pong_ball", "egg"),
    ("orange", "red_grapefruit"), ("pomegranate", "red_onion"), ("gumball", "plasticine"),
    ("nesquik", "english_pepper"),
]
N_AUTO_PAIRS = 5                   # how many "most confused by the model" pairs to report per model

# ---- embedding extraction --------------------------------------------------------------------------------
BATCH_IMAGES = 8                   # photos decoded per batch (each gives 1 + len(AUGMENTATIONS) inputs)
FORWARD_CHUNK = 32                 # inputs per forward pass through the model. Lower it (16, 8) if you get
                                   # "CUDA out of memory" with the large models.
NUM_WORKERS = min(4, os.cpu_count() or 1)   # parallel image loading; set 0 if Windows gives worker errors

# =====================================================================================================
# End of settings
# =====================================================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
OBJECT_IN_FILENAME = re.compile(r"^(.+_o\d+)_\d+$")   # spheres-2027 names: <category>_o0016_02 -> object o0016
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "val", "valid": "val", "validation": "val"}
VERSIONS = ["original", "expanded"]   # original = only the real photos, expanded = + augmented copies


# =====================================================================================================
# Small utilities
# =====================================================================================================
def log(*message):
    """Print with a time stamp, so long runs show progress."""
    print(time.strftime("[%H:%M:%S]"), *message, flush=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def work_dir(smoke=False):
    """Folder for everything a run produces. Smoke tests (random weights) get their own folder."""
    return Path(str(WORK_DIR) + "_smoke") if smoke else WORK_DIR


def results_dir(part, smoke=False):
    return work_dir(smoke) / f"results_part{part}_split{SPLIT_SEED}"


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_image(path, short_side=None):
    """Open a photo the way the camera meant it (EXIF rotation) as RGB; optionally shrink the short side."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if short_side:
        w, h = img.size
        scale = short_side / min(w, h)
        if scale < 1:
            img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
    return img


def models_of_part(part):
    keys = MODELS_PART_A if part == "A" else MODELS_PART_B
    for k in keys:
        assert k in MODELS, f"'{k}' is listed for Part {part} but is not defined in MODELS"
        assert MODELS[k]["part"] == part, f"'{k}' is a Part {MODELS[k]['part']} model, not Part {part}"
    return list(keys)


def parse_model_list(text, part=None):
    """'--models a,b,c' on the command line -> ['a', 'b', 'c'] (checked against MODELS)."""
    keys = [k.strip() for k in text.split(",") if k.strip()]
    for k in keys:
        if k not in MODELS:
            raise SystemExit(f"Unknown model '{k}'. Defined models: {list(MODELS)}")
        if part and MODELS[k]["part"] != part:
            raise SystemExit(f"'{k}' is a Part {MODELS[k]['part']} model, not Part {part}")
    return keys


# =====================================================================================================
# Dataset: find every image, its category and its PHYSICAL OBJECT
# =====================================================================================================
def _pick_column(columns, *candidates):
    for name in candidates:
        if name in columns:
            return columns[name]
    return None


def _find_metadata_csv(data_dir):
    """The metadata CSV anywhere under data_dir that has an image column and a label column."""
    best = None
    for f in sorted(Path(data_dir).rglob("*.csv")):
        try:
            meta = pd.read_csv(f)
        except Exception:
            continue
        cols = {c.lower().strip(): c for c in meta.columns}
        col_path = _pick_column(cols, "path", "filepath", "file_path", "relative_path", "image_path",
                                "file", "filename", "file_name", "image", "img", "image_name")
        col_label = _pick_column(cols, "label", "category", "class", "class_name", "category_name", "target")
        if col_path and col_label and (best is None or len(meta) > len(best[1])):
            best = (f, meta, cols, col_path, col_label)
    return best


def _resolve_paths(raw_paths, data_dir, csv_dir):
    """Paths in a CSV can be absolute, relative to the CSV, relative to data_dir, or bare file names."""
    index, resolved, n_missing = None, [], 0
    for p in map(str, raw_paths):
        hit = next((c for c in (Path(p), csv_dir / p, data_dir / p) if c.is_file()), None)
        if hit is None:
            if index is None:     # file-name index, built only if needed
                index = {}
                for q in data_dir.rglob("*"):
                    if q.suffix.lower() in IMG_EXT:
                        index.setdefault(q.name, []).append(q)
            matches = index.get(Path(p).name, [])
            matches = [m for m in matches if str(m).endswith(p.lstrip("./"))] or matches
            hit = matches[0] if len(matches) == 1 else None
        n_missing += hit is None
        resolved.append(str(hit) if hit else None)
    return resolved, n_missing


def object_from_filename(category, file_stem):
    """spheres-2027 file names carry the object: 'tennis_ball_o0016_02' -> 'tennis_ball/tennis_ball_o0016'.
    Without this, every photo would count as its own object and the same ball could land in both train
    and test (leakage). If a name has no '_o<number>_' part, the photo is its own object (with a warning)."""
    match = OBJECT_IN_FILENAME.match(file_stem)
    return f"{category}/{match.group(1) if match else file_stem}"


def load_dataset(data_dir):
    """Return one row per image: path, label (category), object_id (physical object), split, pair_group.

    Works with either layout (checked in this order):
      a) a metadata CSV anywhere under data_dir (image column + label column; object / split / pair
         columns are used when present) - point --data at the dataset's top folder for this;
      b) folders  .../<category>/<image>.jpg  with the object in the file name (spheres-2027 'images' folder)
         or       .../<category>/<object>/<image>.jpg  (one sub-folder per object);
         an optional train/test folder above the categories is used as the split.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    found = _find_metadata_csv(data_dir)
    if found:
        csv_file, meta, cols, col_path, col_label = found
        col_object = _pick_column(cols, "object_id", "object", "obj_id", "object_name", "item_id", "instance_id")
        col_split = _pick_column(cols, "split", "set", "subset")
        col_pair = _pick_column(cols, "pair", "pair_id", "pair_name", "group", "group_id", "confusing_group")
        if IMAGE_COLUMN in meta.columns and IMAGE_COLUMN != col_path:
            col_path = IMAGE_COLUMN
        paths, n_missing = _resolve_paths(meta[col_path], data_dir, csv_file.parent)
        labels = meta[col_label].astype(str).str.strip()
        if col_object:
            objects = labels + "/" + meta[col_object].astype(str)
        else:
            objects = [object_from_filename(l, Path(str(p)).stem) for l, p in zip(labels, meta[col_path])]
        df = pd.DataFrame(dict(
            path=paths, label=labels, object_id=objects,
            split=meta[col_split].astype(str).str.lower().str.strip().map(SPLIT_NAMES) if col_split else None,
            pair_group=meta[col_pair].astype(str) if col_pair else None))
        if n_missing:
            log(f"WARNING: {n_missing} images listed in {csv_file.name} were not found on disk - left out")
            df = df[df.path.notna()].reset_index(drop=True)
        log(f"Read metadata {csv_file.name}: image column '{col_path}', label '{col_label}', "
            f"object '{col_object or 'from file names'}', split '{col_split}'")
    else:
        rows = []
        for p in sorted(data_dir.rglob("*")):
            if p.suffix.lower() not in IMG_EXT or p.name.startswith("."):
                continue
            folders = list(p.relative_to(data_dir).parts[:-1])
            split = None
            for i, name in enumerate(folders):            # a train/test folder anywhere above the category
                if name.lower() in SPLIT_NAMES:
                    split, folders = SPLIT_NAMES[name.lower()], folders[i + 1:]
                    break
            if len(folders) >= 2:                          # .../<category>/<object>/<image>
                label, obj = folders[-2], f"{folders[-2]}/{folders[-1]}"
            elif len(folders) == 1:                        # .../<category>/<image>, object in the file name
                label, obj = folders[-1], object_from_filename(folders[-1], p.stem)
            else:
                continue
            rows.append(dict(path=str(p), label=label, object_id=obj, split=split, pair_group=None))
        df = pd.DataFrame(rows)
        if df.empty:
            raise SystemExit(f"No images found under {data_dir}")

    df = df.sort_values("path").reset_index(drop=True)      # fixed order -> embedding row i = image i
    photos_per_object = df.groupby("object_id").size()
    if (photos_per_object == 1).mean() > 0.5:
        log("WARNING: most photos are their own 'object' - object information was not found. "
            "The train/test split cannot keep each physical object on one side (leakage risk)!")
    log(f"Dataset: {len(df)} images, {df.label.nunique()} categories, {df.object_id.nunique()} physical objects")
    return df


def keep_classes_with_enough_objects(df):
    """Split the dataset into (categories with >= MIN_OBJECTS_PER_CLASS objects, the left-out rest)."""
    n_objects = df.groupby("label").object_id.nunique()
    left_out = sorted(n_objects[n_objects < MIN_OBJECTS_PER_CLASS].index)
    if left_out:
        log(f"Left out {len(left_out)} categories with fewer than {MIN_OBJECTS_PER_CLASS} physical objects: "
            f"{left_out}")
    keep = ~df.label.isin(left_out)
    return df[keep].copy(), df[~keep].copy()


# =====================================================================================================
# Split: TRAIN / TEST by physical object, then K-FOLD (fit / dev) inside TRAIN
# =====================================================================================================
def split_objects(df, rows, fraction, seed):
    """Divide `rows` into (a, b) so that every physical object is entirely on ONE side.
    Done per category: each category sends round(fraction x its objects) objects to b - at least 1
    whenever it has 2 or more - so every category is both trained and tested."""
    rng = np.random.default_rng(seed)
    sub = df.loc[rows]
    objects_b = set()
    for _, cat in sub.groupby("label"):
        objects = sorted(cat.object_id.unique())
        if len(objects) < 2:
            continue
        rng.shuffle(objects)
        n_b = min(len(objects) - 1, max(1, round(fraction * len(objects))))
        objects_b |= set(objects[:n_b])
    in_b = sub.object_id.isin(objects_b).values
    return np.asarray(rows)[~in_b], np.asarray(rows)[in_b]


def make_train_test_split(df):
    """Return (train_rows, test_rows). Uses the dataset's own split if it has one, otherwise TEST_FRACTION."""
    rows = df.index.values
    if df.split.notna().all() and set(df.split) >= {"train", "test"}:
        train_rows = rows[df.split.isin(["train", "val"]).values]
        test_rows = rows[(df.split == "test").values]
        log("Using the dataset's own train/test split")
    else:
        train_rows, test_rows = split_objects(df, rows, TEST_FRACTION, SPLIT_SEED)
    assert_no_leakage(df, train_rows, test_rows, "train/test")
    return train_rows, test_rows


def make_kfold(df, train_rows):
    """K_FOLDS folds over the TRAIN set, grouped by physical object and stratified by category.
    Returns a list of (fit_rows, dev_rows). The test set is never part of this."""
    from sklearn.model_selection import StratifiedGroupKFold
    sub = df.loc[train_rows]
    n_splits = min(K_FOLDS, sub.object_id.nunique())
    kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SPLIT_SEED)
    folds = []
    for fit_pos, dev_pos in kfold.split(sub, sub.label, groups=sub.object_id):
        fit_rows, dev_rows = train_rows[fit_pos], train_rows[dev_pos]
        assert_no_leakage(df, fit_rows, dev_rows, "fit/dev")
        folds.append((fit_rows, dev_rows))
    return folds


def assert_no_leakage(df, rows_a, rows_b, name):
    shared = set(df.loc[rows_a, "object_id"]) & set(df.loc[rows_b, "object_id"])
    assert not shared, f"LEAKAGE: {len(shared)} physical objects are in both sides of {name}: {list(shared)[:5]}"


def prepare_experiment_data(index):
    """Common start of every experiment step: categories with enough objects, train/test split, k-fold.
    `index` = the image list saved by extract_embeddings.py (one row per embedding row)."""
    data, left_out = keep_classes_with_enough_objects(index)
    train_rows, test_rows = make_train_test_split(data)
    folds = make_kfold(data, train_rows)
    log(f"Experiment data: {data.label.nunique()} categories | train {len(train_rows)} images "
        f"({data.loc[train_rows].object_id.nunique()} objects) | test {len(test_rows)} images "
        f"({data.loc[test_rows].object_id.nunique()} objects) | {len(folds)}-fold CV inside train")
    return data, left_out, train_rows, test_rows, folds


def describe_split(data, train_rows, test_rows, folds):
    """Table of which image is in train / test, and in which fold's dev set (for the record)."""
    table = data[["path", "label", "object_id"]].copy()
    table["set"] = "test"
    table.loc[train_rows, "set"] = "train"
    table["dev_fold"] = -1
    for i, (_, dev_rows) in enumerate(folds):
        table.loc[dev_rows, "dev_fold"] = i
    return table


# =====================================================================================================
# Embeddings saved by extract_embeddings.py
# =====================================================================================================
def embeddings_dir(model_key, smoke=False):
    return work_dir(smoke) / "embeddings" / model_key


def load_index(smoke=False):
    f = work_dir(smoke) / "image_index.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found - run extract_embeddings.py first")
    return pd.read_csv(f)


def load_embeddings(model_key, smoke=False):
    """{'original': array N x D, 'mirror': array N x D, ...} + the model's info (meta.json)."""
    folder = embeddings_dir(model_key, smoke)
    meta = json.loads((folder / "meta.json").read_text())
    emb = {"original": np.load(folder / "original.npy")}
    for aug in AUGMENTATIONS:
        emb[aug] = np.load(folder / f"{aug}.npy")
    return emb, meta


def training_matrix(emb, rows, version):
    """Rows of the training set as a matrix. 'expanded' adds the augmented copy of EACH of these rows
    (one per augmentation). Only ever called with fit/train rows - never with dev or test rows."""
    blocks = [emb["original"][rows]]
    if version == "expanded":
        blocks += [emb[aug][rows] for aug in AUGMENTATIONS]
    return np.concatenate(blocks)


def training_labels(labels, rows, version):
    n_copies = 1 + (len(AUGMENTATIONS) if version == "expanded" else 0)
    return np.tile(labels[rows], n_copies)


# =====================================================================================================
# Classifiers
# =====================================================================================================
def _torch_head_class():
    """A small PyTorch classifier with a scikit-learn interface (defined lazily: torch is imported only
    when needed)."""
    import torch
    import torch.nn as nn
    from sklearn.base import BaseEstimator, ClassifierMixin

    class TorchHead(BaseEstimator, ClassifierMixin):
        """New final layer(s) trained with cross-entropy on top of frozen embeddings.
        hidden=0 -> one linear layer ("linear_head"); hidden>0 -> one hidden layer + GELU ("mlp_head")."""

        def __init__(self, hidden=0, weight_decay=1e-4, dropout=0.3, lr=1e-3, epochs=HEAD_EPOCHS, seed=SEED):
            self.hidden, self.weight_decay, self.dropout = hidden, weight_decay, dropout
            self.lr, self.epochs, self.seed = lr, epochs, seed

        def fit(self, X, y):
            torch.manual_seed(self.seed)
            run_on = device()
            self.classes_ = np.unique(y)
            targets = torch.tensor(np.searchsorted(self.classes_, y), device=run_on)
            self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-6          # standardise the features
            inputs = torch.tensor((X - self.mean_) / self.std_, dtype=torch.float32, device=run_on)
            n_in, n_out = X.shape[1], len(self.classes_)
            if self.hidden:
                layers = [nn.Dropout(self.dropout), nn.Linear(n_in, self.hidden), nn.GELU(),
                          nn.Dropout(self.dropout), nn.Linear(self.hidden, n_out)]
            else:
                layers = [nn.Dropout(self.dropout), nn.Linear(n_in, n_out)]
            self.net_ = nn.Sequential(*layers).to(run_on)
            optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
            self.net_.train()
            for _ in range(self.epochs):
                order = torch.randperm(len(inputs), device=run_on)
                for start in range(0, len(inputs), 256):
                    batch = order[start:start + 256]
                    optimizer.zero_grad()
                    loss_fn(self.net_(inputs[batch]), targets[batch]).backward()
                    optimizer.step()
            self.net_ = self.net_.cpu().eval()
            return self

        def predict_proba(self, X):
            with torch.no_grad():
                inputs = torch.tensor((X - self.mean_) / self.std_, dtype=torch.float32)
                return torch.softmax(self.net_(inputs), 1).numpy()

        def predict(self, X):
            return self.classes_[self.predict_proba(X).argmax(1)]

    return TorchHead


def is_torch_classifier(name):
    return name in ("linear_head", "mlp_head")


def make_classifier(name, params, n_train_rows):
    """Build one classifier with the given hyperparameters (one point of its PARAM_GRIDS grid)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    from sklearn.svm import SVC

    if name == "knn":        # L2-normalised + euclidean distance = ranking by cosine similarity
        k = min(params["n_neighbors"], n_train_rows)
        return make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000))
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=params["C"], gamma="scale", random_state=SEED))
    if name == "rf":
        return RandomForestClassifier(n_estimators=RF_TREES, max_features=params["max_features"],
                                      n_jobs=1, random_state=SEED)
    if name == "linear_head":
        return _torch_head_class()(hidden=0, **params)
    if name == "mlp_head":
        return _torch_head_class()(**params)
    raise ValueError(f"unknown classifier {name}")


def prediction_confidence(clf, X):
    """Confidence of each prediction: top probability, or softmax of the SVM's decision scores."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X).max(1)
    scores = clf.decision_function(X)
    scores = np.exp(scores - scores.max(1, keepdims=True))
    return (scores / scores.sum(1, keepdims=True)).max(1)


def _score_one_fold(name, params, emb, labels, fit_rows, dev_rows, version):
    """Train on one fold's FIT rows (+ their augmented copies if expanded), macro-F1 on its DEV rows
    (original photos only)."""
    from sklearn.metrics import f1_score
    X = training_matrix(emb, fit_rows, version)
    clf = make_classifier(name, params, len(X)).fit(X, training_labels(labels, fit_rows, version))
    return f1_score(labels[dev_rows], clf.predict(emb["original"][dev_rows]), average="macro")


def tune_and_test(name, emb, labels, train_rows, test_rows, folds, version):
    """One classifier on one model's embeddings, one dataset version:
      1. every hyperparameter combination in PARAM_GRIDS[name] -> mean dev macro-F1 over the k folds;
      2. best combination -> refit on ALL train rows (+ their augmented copies if expanded);
      3. evaluate ONCE on the test rows (original photos only).
    Returns a dict with the scores, the chosen hyperparameters and the test predictions."""
    from joblib import Parallel, delayed
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import ParameterGrid

    grid = list(ParameterGrid(PARAM_GRIDS[name]))
    jobs = [(p, fit_rows, dev_rows) for p in grid for fit_rows, dev_rows in folds]
    if is_torch_classifier(name) or N_JOBS == 1:     # torch heads use the GPU: run them one by one
        scores = [_score_one_fold(name, p, emb, labels, f, d, version) for p, f, d in jobs]
    else:
        scores = Parallel(n_jobs=N_JOBS)(delayed(_score_one_fold)(name, p, emb, labels, f, d, version)
                                         for p, f, d in jobs)
    per_combo = np.array(scores).reshape(len(grid), len(folds))
    best = int(per_combo.mean(1).argmax())
    best_params = grid[best]

    X_train = training_matrix(emb, train_rows, version)
    start = time.perf_counter()
    clf = make_classifier(name, best_params, len(X_train)).fit(X_train, training_labels(labels, train_rows, version))
    fit_seconds = time.perf_counter() - start
    X_test = emb["original"][test_rows]
    pred = clf.predict(X_test)
    return dict(classifier=name, version=version, best_params=json.dumps(best_params),
                dev_f1_mean=per_combo[best].mean(), dev_f1_std=per_combo[best].std(),
                test_accuracy=accuracy_score(labels[test_rows], pred),
                test_macro_f1=f1_score(labels[test_rows], pred, average="macro"),
                fit_seconds=fit_seconds, train_rows_used=len(X_train),
                predictions=pred, confidence=prediction_confidence(clf, X_test), model_object=clf)


# =====================================================================================================
# Shared plotting helper
# =====================================================================================================
def square_thumbnail(path, size=200):
    """Centre square crop of a photo, for the image galleries."""
    img = load_image(path, size)
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))


# =====================================================================================================
# Experiment runners - called by part_a.py and part_b.py (identical protocol for both parts)
# =====================================================================================================
def run_classifier_experiments(part, model_keys, classifiers, smoke=False):
    """EXPERIMENT 1 (original vs expanded) for one part.
    For every model x classifier x version (original / expanded):
      k-fold on the train set chooses the hyperparameters -> refit on all train -> evaluate once on test.
    Saves to workspace/results_part<A|B>/:
      results.csv          one row per model x classifier x version (dev score, test scores, chosen params)
      results_table.md     test accuracy / macro-F1, original vs expanded side by side
      test_predictions.csv every test prediction of every configuration (used by analysis.py)
      split.csv            which photo is in train / test and in which fold's dev set
    """
    index = load_index(smoke)
    labels = index.label.to_numpy(dtype=str)
    data, left_out, train_rows, test_rows, folds = prepare_experiment_data(index)
    out = results_dir(part, smoke)
    out.mkdir(parents=True, exist_ok=True)
    describe_split(data, train_rows, test_rows, folds).to_csv(out / "split.csv")
    left_out.to_csv(out / "left_out_categories.csv")

    results, predictions = [], []
    for model_key in model_keys:
        emb, meta = load_embeddings(model_key, smoke)
        for clf_name in classifiers:
            for version in VERSIONS:
                t0 = time.perf_counter()
                r = tune_and_test(clf_name, emb, labels, train_rows, test_rows, folds, version)
                log(f"  {model_key:18s} {clf_name:11s} {version:8s} dev F1 {r['dev_f1_mean']:.3f}±{r['dev_f1_std']:.3f}"
                    f" | test acc {r['test_accuracy']:.3f} F1 {r['test_macro_f1']:.3f} | params {r['best_params']}"
                    f" | {time.perf_counter() - t0:.0f}s")
                predictions.append(pd.DataFrame(dict(
                    model=model_key, classifier=clf_name, version=version, row=test_rows,
                    path=index.path.to_numpy(dtype=str)[test_rows], true=labels[test_rows],
                    pred=r.pop("predictions"), confidence=r.pop("confidence"))))
                r.pop("model_object")
                results.append(dict(part=part, model=model_key, **r))
        # write after every model, so an interrupted run keeps what is finished
        pd.DataFrame(results).to_csv(out / "results.csv", index=False)
        pd.concat(predictions).to_csv(out / "test_predictions.csv", index=False)

    table = pd.DataFrame(results).pivot_table(index=["model", "classifier"], columns="version",
                                              values=["test_accuracy", "test_macro_f1"]).round(3)
    try:
        (out / "results_table.md").write_text(table.to_markdown())
    except ImportError:            # pandas needs the 'tabulate' package for markdown
        (out / "results_table.md").write_text(table.to_string())
    log("Results (test set):\n" + table.to_string())
    return pd.DataFrame(results)


def best_params_for(results, model_key, clf_name, version):
    """The hyperparameters chosen by k-fold for this model / classifier / version (dict)."""
    row = results[(results.model == model_key) & (results.classifier == clf_name) & (results.version == version)]
    return json.loads(row.best_params.iloc[0])


def run_augmentation_ablation(part, model_keys, results, classifier="logreg", smoke=False):
    """Extra detail for experiment 1: which augmentation helps and which hurts.
    Train set = original photos + ONE augmentation type at a time (the classifier keeps the hyperparameters
    k-fold chose for the full expanded set); dev (k-fold mean) and test macro-F1. Saves augmentation_ablation.csv."""
    from sklearn.metrics import f1_score
    index = load_index(smoke)
    labels = index.label.to_numpy(dtype=str)
    data, _, train_rows, test_rows, folds = prepare_experiment_data(index)
    rows = []
    for model_key in model_keys:
        emb, _ = load_embeddings(model_key, smoke)
        params = best_params_for(results, model_key, classifier, "expanded")
        for aug in ["none"] + AUGMENTATIONS:
            def fit_on(train_part):
                blocks = [emb["original"][train_part]] + ([] if aug == "none" else [emb[aug][train_part]])
                y = np.tile(labels[train_part], len(blocks))
                return make_classifier(classifier, params, len(y)).fit(np.concatenate(blocks), y)
            dev = [f1_score(labels[d], fit_on(f).predict(emb["original"][d]), average="macro") for f, d in folds]
            test = f1_score(labels[test_rows], fit_on(train_rows).predict(emb["original"][test_rows]), average="macro")
            rows.append(dict(part=part, model=model_key, classifier=classifier, added_augmentation=aug,
                             dev_f1_mean=np.mean(dev), dev_f1_std=np.std(dev), test_macro_f1=test))
        log(f"  augmentation ablation done for {model_key}")
    table = pd.DataFrame(rows)
    table.to_csv(results_dir(part, smoke) / "augmentation_ablation.csv", index=False)
    log("Augmentation ablation (test macro-F1):\n" +
        table.pivot_table(index="model", columns="added_augmentation", values="test_macro_f1").round(3).to_string())
    return table


def run_fewshot(part, model_keys, results, k_values, n_seeds, classifiers, smoke=False):
    """EXPERIMENT 3: few-shot. Train with only k photos per category (sampled from the TRAIN set, several
    random seeds), test on the same full test set. k-fold cannot tune hyperparameters with 1-5 photos, so
    each classifier keeps the hyperparameters k-fold chose on the full train set (kNN: n_neighbors <= k).
    Saves fewshot.csv and fewshot.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, f1_score

    index = load_index(smoke)
    labels = index.label.to_numpy(dtype=str)
    data, _, train_rows, test_rows, _ = prepare_experiment_data(index)
    train_table = data.loc[train_rows]
    rows = []
    for model_key in model_keys:
        emb, _ = load_embeddings(model_key, smoke)
        for clf_name in classifiers:
            for version in VERSIONS:
                params = best_params_for(results, model_key, clf_name, version)
                for k in k_values:
                    for seed in range(n_seeds):
                        rng = np.random.default_rng([SEED, seed, k])
                        chosen = np.concatenate([rng.choice(cat.index.values, min(k, len(cat)), replace=False)
                                                 for _, cat in train_table.groupby("label")])
                        X = training_matrix(emb, chosen, version)
                        p = dict(params)
                        if clf_name == "knn":
                            p["n_neighbors"] = min(p["n_neighbors"], k)
                        clf = make_classifier(clf_name, p, len(X)).fit(X, training_labels(labels, chosen, version))
                        pred = clf.predict(emb["original"][test_rows])
                        rows.append(dict(part=part, model=model_key, classifier=clf_name, version=version, k=k,
                                         seed=seed, test_accuracy=accuracy_score(labels[test_rows], pred),
                                         test_macro_f1=f1_score(labels[test_rows], pred, average="macro")))
        log(f"  few-shot done for {model_key}")
    table = pd.DataFrame(rows)
    out = results_dir(part, smoke)
    table.to_csv(out / "fewshot.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for (model_key, clf_name, version), g in table.groupby(["model", "classifier", "version"]):
        stats = g.groupby("k").test_macro_f1.agg(["mean", "std"])
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], marker="o", capsize=3,
                    linestyle="--" if version == "expanded" else "-",
                    label=f"{model_key} / {clf_name} / {version}")
    ax.set_xscale("log")
    ax.set_xticks(k_values, [str(k) for k in k_values])
    ax.set_xlabel("training photos per category (k)")
    ax.set_ylabel("test macro-F1 (mean ± std over seeds)")
    ax.set_title(f"Part {part}: few-shot learning")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fewshot.png", dpi=150)
    plt.close(fig)
    return table
