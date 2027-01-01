"""
extract_embeddings.py - STEP 1: load the dataset, make the augmentations, compute the embeddings.

For every model in MODELS_PART_A and MODELS_PART_B (common.py) this script:
  1. loads the frozen pretrained model (no fine-tuning: weights locked, eval mode, no gradients);
  2. passes every photo through it with the model's OWN preprocessing (input size, normalisation)
     -> the "original" embeddings;
  3. passes an augmented copy of every photo through it, one copy per augmentation in AUGMENTATIONS
     (mirror, rotation by 90 degrees, RGB channel shift, Gaussian blur, random crop/scale)
     -> the embeddings of the "expanded" dataset;
  4. records the model's cost: number of parameters, size, time per image, memory;
  5. saves everything to workspace/embeddings/<model>/ .

This is done only ONCE per model: later runs reuse the saved files. A model is recomputed only if its
settings change (model name, input size, augmentation settings, the image list) or with --force.

About augmentation and the test set: augmented copies are computed for every photo, so that the
train/test split can be changed later (TEST_FRACTION, K_FOLDS) without recomputing anything. The
experiments (part_a.py / part_b.py) only ever ADD the augmented copies of TRAINING photos (the fit part
of each fold); the dev and test photos are always the original, un-augmented photos.

Usage:
    python extract_embeddings.py --data "C:\\path\\to\\dataset"                  all models of both parts
    python extract_embeddings.py --data "..." --models resnet50,dino_vits16      only these models
    python extract_embeddings.py --data "..." --smoke                           random weights, pipeline test
"""
import argparse
import gc
import hashlib
import json
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import common
from common import AUG_SETTINGS, AUGMENTATIONS, MODELS, log

# =====================================================================================================
# SETTINGS of this step (the shared ones - models, augmentations, batch sizes - are in common.py)
# =====================================================================================================
TIMING_WARMUP_BATCHES = 1     # first forward passes are slow (GPU warm-up) - left out of time per image


# =====================================================================================================
# 1. Augmentations
# =====================================================================================================
def augment(img, aug_name, rng):
    """Return ONE augmented copy of a PIL image. `rng` is a seeded random generator, so the same photo
    gets exactly the same augmented copy for every model (a fair comparison between models)."""
    if aug_name == "mirror":
        return ImageOps.mirror(img)

    if aug_name == "rotate90":
        return img.rotate(90 * rng.choice([1, -1]), expand=True)        # 90 degrees left or right

    if aug_name == "rgb_shift":
        pixels = np.asarray(img).astype(np.int16)
        m = AUG_SETTINGS["rgb_shift_max"]
        shift = rng.integers(-m, m + 1, size=3)                         # one random offset per channel
        return Image.fromarray(np.clip(pixels + shift, 0, 255).astype(np.uint8))

    if aug_name == "gaussian_blur":
        radius = rng.uniform(*AUG_SETTINGS["blur_radius"])
        return img.filter(ImageFilter.GaussianBlur(radius))

    if aug_name == "random_crop_scale":
        w, h = img.size
        for _ in range(10):                                             # find a crop that fits the photo
            area = rng.uniform(*AUG_SETTINGS["crop_area"]) * w * h
            aspect = np.exp(rng.uniform(*np.log(AUG_SETTINGS["crop_aspect"])))
            cw, ch = int(round(np.sqrt(area * aspect))), int(round(np.sqrt(area / aspect)))
            if 0 < cw <= w and 0 < ch <= h:
                left, top = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
                return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)
        return img

    raise ValueError(f"unknown augmentation '{aug_name}' (check AUGMENTATIONS in common.py)")


def save_augmentation_examples(index, out_folder, n_photos=4):
    """A picture of a few photos with all their augmented copies - to check the augmentations by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = np.random.default_rng(common.SEED).choice(len(index), min(n_photos, len(index)), replace=False)
    columns = ["original"] + AUGMENTATIONS
    fig, axes = plt.subplots(len(picks), len(columns), figsize=(2.2 * len(columns), 2.3 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(picks):
        img = common.load_image(index.path[row], common.PRE_RESIZE)
        for c, name in enumerate(columns):
            shown = img if name == "original" else augment(img, name, augmentation_rng(row, c - 1))
            axes[r, c].imshow(shown)
            axes[r, c].set_title(name if r == 0 else "", fontsize=9)
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(out_folder / "augmentation_examples.png", dpi=110)
    plt.close(fig)


def augmentation_rng(row, aug_number):
    """Random generator for one (photo, augmentation): fixed by the seed, the same for every model."""
    return np.random.default_rng([common.SEED, int(row), int(aug_number)])


# =====================================================================================================
# 2. Image loading for the model
# =====================================================================================================
class PhotoVersions:
    """torch Dataset: photo i -> tensor [1 + number of augmentations, 3, H, W].
    Position 0 is the original photo, then one augmented copy per augmentation. Each photo is read from
    disk only once, and each version goes through the model's own preprocessing."""

    def __init__(self, paths, model_transform):
        self.paths, self.model_transform = list(paths), model_transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, row):
        import torch
        img = common.load_image(self.paths[row], common.PRE_RESIZE)
        versions = [img] + [augment(img, name, augmentation_rng(row, i)) for i, name in enumerate(AUGMENTATIONS)]
        return torch.stack([self.model_transform(v) for v in versions])


# =====================================================================================================
# 3. Frozen models
# =====================================================================================================
def load_frozen_model(model_key, pretrained=True):
    """timm model without its classification layer (num_classes=0 -> it outputs the embedding),
    locked: eval mode and requires_grad=False on every weight. Returns (model, its preprocessing, info)."""
    import timm

    spec = MODELS[model_key]
    extra = {"img_size": spec["img_size"]} if "img_size" in spec else {}
    weights_url = spec.get("weights_url")
    model = timm.create_model(spec["timm_name"], pretrained=pretrained and not weights_url, num_classes=0, **extra)
    if pretrained and weights_url:
        load_official_checkpoint(model, weights_url, spec.get("ckpt_prefix", ""))
    model.eval().to(common.device())
    for weight in model.parameters():
        weight.requires_grad_(False)                                    # frozen: no fine-tuning

    data_config = timm.data.resolve_model_data_config(model)            # the model's own size / mean / std
    if "img_size" in spec:
        data_config["input_size"] = (3, spec["img_size"], spec["img_size"])
    transform = timm.data.create_transform(**data_config, is_training=False)
    n_params = sum(w.numel() for w in model.parameters())
    info = dict(input_size=int(data_config["input_size"][-1]), mean=list(data_config["mean"]),
                std=list(data_config["std"]), params_M=n_params / 1e6, size_MB_fp32=n_params * 4 / 2**20)
    return model, transform, info


def load_official_checkpoint(model, url, prefix):
    """Load a checkpoint that is not on timm (MoCo v3) into a timm model with the same layer names.
    Only backbone weights (keys starting with `prefix`) are kept; fc / projector / predictor are dropped.
    Stops with an error if backbone weights are missing - so the model can never run with random weights."""
    import torch
    checkpoint = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
    weights = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    weights = {k: v for k, v in weights.items() if not k.startswith(("fc.", "head.", "projector", "predictor"))}
    missing, ignored = model.load_state_dict(weights, strict=False)
    assert not missing, f"checkpoint {url} is missing backbone weights: {missing[:5]}"
    log(f"  loaded {len(weights)} weight tensors from {url} ({len(ignored)} non-backbone keys ignored)")


def activation_memory_mb(model, input_size):
    """Memory of all intermediate outputs for ONE image (upper bound; used when there is no GPU)."""
    import torch
    total = [0]
    hooks = [m.register_forward_hook(lambda m, i, o: total.__setitem__(
        0, total[0] + (o.numel() * o.element_size() if torch.is_tensor(o) else 0)))
        for m in model.modules() if not list(m.children())]
    with torch.inference_mode():
        model(torch.zeros(1, 3, input_size, input_size, device=common.device()))
    for h in hooks:
        h.remove()
    return total[0] / 2**20


# =====================================================================================================
# 4. Extraction with "done once" check
# =====================================================================================================
def settings_fingerprint(model_key, paths, smoke):
    """Everything that changes the embeddings. If it differs from the saved one, the model is redone."""
    spec = MODELS[model_key]
    return dict(timm_name=spec["timm_name"], img_size=spec.get("img_size"), weights_url=spec.get("weights_url"),
                pretrained=not smoke, pre_resize=common.PRE_RESIZE, augmentations=AUGMENTATIONS,
                aug_settings={k: list(v) if isinstance(v, tuple) else v for k, v in AUG_SETTINGS.items()},
                seed=common.SEED, n_images=len(paths),
                image_list_md5=hashlib.md5("\n".join(paths).encode()).hexdigest())


def is_up_to_date(model_key, paths, smoke):
    folder = common.embeddings_dir(model_key, smoke)
    meta_file = folder / "meta.json"
    needed = ["original.npy"] + [f"{a}.npy" for a in AUGMENTATIONS]
    if not meta_file.exists() or not all((folder / f).exists() for f in needed):
        return False, "not extracted yet"
    saved = json.loads(meta_file.read_text()).get("fingerprint")
    wanted = json.loads(json.dumps(settings_fingerprint(model_key, paths, smoke)))
    if saved != wanted:
        changed = [k for k in wanted if saved is None or saved.get(k) != wanted[k]]
        return False, f"settings changed: {changed}"
    return True, "up to date"


def extract_model(model_key, index, smoke=False):
    """Compute and save the original + augmented embeddings of every image for one model."""
    import torch
    from torch.utils.data import DataLoader

    run_on = common.device()
    spec = MODELS[model_key]
    log(f"Extracting {model_key} ({spec['timm_name']}, Part {spec['part']}) on {run_on}")
    if run_on == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model, transform, info = load_frozen_model(model_key, pretrained=not smoke)

    loader = DataLoader(PhotoVersions(index.path, transform), batch_size=common.BATCH_IMAGES,
                        num_workers=common.NUM_WORKERS, shuffle=False)
    n_versions = 1 + len(AUGMENTATIONS)
    outputs, forward_ms, done = [], [], 0
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader):
            inputs = batch.flatten(0, 1).to(run_on)                     # [photos x versions, 3, H, W]
            pieces = []
            for start in range(0, len(inputs), common.FORWARD_CHUNK):
                chunk = inputs[start:start + common.FORWARD_CHUNK]
                if run_on == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pieces.append(model(chunk).float().cpu())
                if run_on == "cuda":
                    torch.cuda.synchronize()
                if batch_number >= TIMING_WARMUP_BATCHES:
                    forward_ms.append((time.perf_counter() - t0) * 1000 / len(chunk))
            outputs.append(torch.cat(pieces).view(len(batch), n_versions, -1).numpy())
            done += len(batch)
            if batch_number % 20 == 0:
                log(f"  {model_key}: {done}/{len(index)} photos")
    all_versions = np.concatenate(outputs)                              # [photos, versions, embedding dim]

    folder = common.embeddings_dir(model_key, smoke)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "original.npy", all_versions[:, 0])
    for i, aug in enumerate(AUGMENTATIONS, start=1):
        np.save(folder / f"{aug}.npy", all_versions[:, i])

    info.update(model=model_key, part=spec["part"], timm_name=spec["timm_name"],
                pretraining=spec["pretraining"], source=spec["source"], embed_dim=int(all_versions.shape[2]),
                ms_per_image=float(np.median(forward_ms)) if forward_ms else None, device=run_on,
                gpu_peak_MB=torch.cuda.max_memory_allocated() / 2**20 if run_on == "cuda" else None,
                activations_MB_per_image=activation_memory_mb(model, info["input_size"]),
                forward_batch=common.FORWARD_CHUNK,
                fingerprint=settings_fingerprint(model_key, list(index.path), smoke))
    (folder / "meta.json").write_text(json.dumps(info, indent=2))
    log(f"  saved {all_versions.shape[0]} photos x {n_versions} versions x {all_versions.shape[2]} dims "
        f"| {info['params_M']:.1f}M params | {info['ms_per_image'] or 0:.1f} ms/image")
    del model
    gc.collect()
    if run_on == "cuda":
        torch.cuda.empty_cache()


def ensure_embeddings(model_keys, data_dir=None, smoke=False, force=False):
    """Make sure every model in `model_keys` has up-to-date embeddings; extract the missing ones.
    Called by this script and by part_a.py / part_b.py, so each part also runs end to end by itself."""
    out = common.work_dir(smoke)
    index_file = out / "image_index.csv"
    if data_dir is not None:
        index = common.load_dataset(data_dir)[["path", "label", "object_id", "split", "pair_group"]]
        out.mkdir(parents=True, exist_ok=True)
        if index_file.exists():
            old = common.pd.read_csv(index_file)
            if list(old.path) != list(index.path):
                log("The image list changed since the last extraction - all models will be redone")
        index.to_csv(index_file, index=False)
    elif index_file.exists():
        index = common.load_index(smoke)
    else:
        raise SystemExit("No embeddings yet: give the dataset folder with --data")

    if not (out / "augmentation_examples.png").exists() or data_dir is not None:
        save_augmentation_examples(index, out)
    for key in model_keys:
        ok, reason = is_up_to_date(key, list(index.path), smoke)
        if ok and not force:
            log(f"{key}: embeddings already saved - reused")
            continue
        if data_dir is None:
            raise SystemExit(f"{key}: {reason}. Run again with --data so the images can be read.")
        log(f"{key}: {reason if not force else 'forced'} -> extracting")
        extract_model(key, index, smoke)
    return index


def main():
    parser = argparse.ArgumentParser(description="Step 1: embeddings of every image for every model (done once).")
    parser.add_argument("--data", default=str(common.DATA_DIR), help="dataset folder")
    parser.add_argument("--models", default=None, help="comma-separated model keys (default: both parts' lists)")
    parser.add_argument("--smoke", action="store_true", help="random weights: tests the pipeline, numbers mean nothing")
    parser.add_argument("--force", action="store_true", help="recompute even if saved embeddings are up to date")
    args = parser.parse_args()

    keys = common.parse_model_list(args.models) if args.models else \
        common.models_of_part("A") + common.models_of_part("B")
    common.set_seed()
    log(f"Step 1 | device={common.device()} | models={keys}")
    ensure_embeddings(keys, args.data, args.smoke, args.force)

    # one table with the cost of every model (used by analysis.py)
    rows = []
    for key in keys:
        meta = json.loads((common.embeddings_dir(key, args.smoke) / "meta.json").read_text())
        rows.append({k: meta[k] for k in ("model", "part", "timm_name", "pretraining", "source", "embed_dim",
                                          "input_size", "params_M", "size_MB_fp32", "ms_per_image",
                                          "gpu_peak_MB", "activations_MB_per_image", "device")})
    table = common.pd.DataFrame(rows)
    table.to_csv(common.work_dir(args.smoke) / "model_costs.csv", index=False)
    log("Model costs:\n" + table[["model", "part", "params_M", "size_MB_fp32", "ms_per_image"]].round(2).to_string(index=False))
    log(f"Step 1 done. Embeddings are in {(common.work_dir(args.smoke) / 'embeddings').resolve()}")


if __name__ == "__main__":
    main()
