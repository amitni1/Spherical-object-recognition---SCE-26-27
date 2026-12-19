# Spherical-object-recognition---SCE-26-27

Frozen pretrained models turn every photo into an embedding; classifiers trained on the embeddings tell
the categories apart. Part A uses supervised models (pretrained with labels); Part B uses self-supervised
and contrastive models (pretrained without labels).

## How to run (in order)

```
conda activate dlproj
cd /d C:\dl_project
python check_dataset.py "C:\path\to\dataset"          0. dataset read correctly? no leakage?
python extract_embeddings.py --data "C:\path\to\dataset"   1. embeddings of every model (once)
python part_a.py                                       2. Part A experiments
python part_b.py                                       3. Part B experiments
python analysis.py                                     4. graphs + tables + comparisons
```

- Each part file also runs end to end alone: `python part_a.py --data "C:\path\to\dataset"` computes
  any missing embeddings first.
- `--models a,b` runs only some models (quick tests). `--smoke` runs with random weights and writes to
  `workspace_smoke` (pipeline test only - the numbers mean nothing).
- **Point `--data` at the dataset's top folder** (the one that contains `images` and the metadata CSV, if
  there is one). Pointing it at the `images` folder also works: the physical object is then read from the
  file name (`tennis_ball_o0016_02.jpg` -> object `o0016`).

## Code structure

```
dl_project/
├── common.py               shared SETTINGS + helpers (imported by all steps, not run directly)
├── extract_embeddings.py   STEP 1  dataset -> augmentations -> embeddings of every model (done once)
├── part_a.py               STEP 2  Part A experiments: k-fold tuning, original vs expanded
├── part_b.py               STEP 3  Part B experiments: same protocol + few-shot
├── analysis.py             STEP 4  per-model analysis, Part A vs B, MoCo vs DINO, fusion, summary
├── check_dataset.py        tool: dataset summary + leakage check (run before step 1)
├── check_photos.py         tool: check a student's photos before uploading to Moodle
├── find_label_errors.py    tool (optional part): find suspicious labels / duplicates in the dataset
├── requirements.txt
└── README.md
```

How the files depend on each other:

```
common.py  <──  extract_embeddings.py  <──  part_a.py ──┐
   ^                                        part_b.py ──┼──>  analysis.py
   └─────────────────────────────────────────────────────┘
```

### What each file contains

**common.py**: settings at the top, then:
- `MODELS`: every model (timm name + tag, part, pretraining, source), plus `MODELS_PART_A` / `MODELS_PART_B`, the selection lists;
- dataset loading (`load_dataset`), including the object ID from the file name;
- the train/test split by physical object (`make_train_test_split`) and the k-fold inside train (`make_kfold`), with leakage checks;
- the 6 classifiers and their hyperparameter grids (`make_classifier`, `PARAM_GRIDS`);
- `tune_and_test`: k-fold hyperparameter search, then a refit on all train, then one evaluation on test;
- the experiment runners used by both parts (experiment 1, augmentation ablation, few-shot).

**extract_embeddings.py**:
- the 5 augmentations (`augment`), plus a picture of them, `augmentation_examples.png`;
- frozen models (`load_frozen_model`) with each model's own preprocessing, and MoCo v3's official checkpoint;
- one pass per photo: the original plus its 5 augmented copies through the model;
- saves `workspace/embeddings/<model>/{original,mirror,rotate90,rgb_shift,gaussian_blur,random_crop_scale}.npy`, plus `meta.json` with the cost (parameters, MB, ms/image, memory);
- "done once": a model is recomputed only if its settings or the image list change (or with `--force`).

**part_a.py / part_b.py**: the part's own settings at the top (classifiers, ablation, few-shot), then:
the embeddings (computed if missing), experiment 1, the augmentation ablation, and few-shot (Part B).

**analysis.py**: the per-model analysis, every comparison across models, experiments 2–5, and `summary.txt`.

## Settings: where to change what

| What | Where |
|---|---|
| Dataset / output folders | `common.py`: `DATA_DIR`, `WORK_DIR` (or `--data`) |
| Full photo vs ready-made crop | `common.py`: `IMAGE_COLUMN` |
| Minimum objects per category | `common.py`: `MIN_OBJECTS_PER_CLASS` |
| **Test split ratio** | `common.py`: `TEST_FRACTION` |
| **k of the k-fold** | `common.py`: `K_FOLDS` |
| **Which models run** | `common.py`: `MODELS_PART_A`, `MODELS_PART_B` (add new models to `MODELS`) |
| Augmentations and their strength | `common.py`: `AUGMENTATIONS`, `AUG_SETTINGS` |
| Classifiers and hyperparameter grids | `common.py`: `CLASSIFIERS`, `PARAM_GRIDS`, `RF_TREES`, `HEAD_EPOCHS` |
| Expected confusing pairs | `common.py`: `CONFUSING_PAIRS` |
| GPU memory errors | `common.py`: lower `FORWARD_CHUNK` (32 → 16 → 8) |
| Windows worker errors | `common.py`: `NUM_WORKERS = 0` |
| Few-shot k values / seeds / classifiers | `part_b.py` (and `part_a.py`, where `RUN_FEWSHOT = False`) |
| Augmentation ablation on/off | `part_a.py`, `part_b.py`: `RUN_AUGMENTATION_ABLATION` |
| Fusion / open-set / retrieval / gallery sizes | `analysis.py` settings |

Changing `TEST_FRACTION`, `K_FOLDS`, classifiers or grids does **not** require recomputing embeddings.
Changing a model, `PRE_RESIZE` or the augmentations does; step 1 detects that and redoes only those models.

## Outputs (`workspace/`)

| File | Made by |
|---|---|
| `image_index.csv`, `augmentation_examples.png`, `model_costs.csv`, `embeddings/<model>/` | step 1 |
| `results_partA/` and `results_partB/`: `results.csv`, `results_table.md`, `test_predictions.csv`, `split.csv`, `left_out_categories.csv`, `augmentation_ablation.csv`; plus `fewshot.csv` and `fewshot.png` in Part B | steps 2–3 |
| `analysis/models/<model>/`: confusion matrix, confusing pairs, UMAP, retrieval, error gallery, per-class report | step 4 |
| `analysis/`: `summary_table`, `tradeoff`, `exp1`–`exp5`, `classifier_heatmap`, `augmentation_ablation`, disagreement galleries, `open_set`, `summary.txt` | step 4 |

## The plan, item by item

| Plan item | Where it is done |
|---|---|
| Original photos | `extract_embeddings.py`: `original.npy` |
| 5 extra photos per image: mirror, rotation by 90°, RGB channel shift, Gaussian blur, random crop/scale | `extract_embeddings.augment` (settings: `common.AUGMENTATIONS`, `AUG_SETTINGS`) |
| Augmented copies used on the train set only | `common.training_matrix`: only fit/train rows get their copies; dev and test are always original photos |
| Models on each dataset version (effect of more images) | experiment 1: `common.run_classifier_experiments`, versions `original` / `expanded` |
| Embeddings of both versions for every model, frozen, done only once | `extract_embeddings.py` (`requires_grad=False`, `eval()`, saved and reused) |
| Part A / Part B model lists | `common.MODELS_PART_A`, `MODELS_PART_B` |
| Each model's own preprocessing | `load_frozen_model`: timm's data config of each model |
| Parameters, model size, time per image, memory | `meta.json` per model, `model_costs.csv`, `analysis/summary_table` |
| 6 classifiers (kNN, logistic regression, SVM-RBF, random forest, linear head, MLP head) | `common.make_classifier` |
| Split by physical object | `common.split_objects`, plus leakage asserts |
| Train/test split, k-fold on train (fit/dev) to tune hyperparameters, test on test; ratio and k easy to change | `common.make_train_test_split`, `make_kfold`, `tune_and_test`; `TEST_FRACTION`, `K_FOLDS` |
| Augmented photos added to the fit set only | `common._score_one_fold` (fit rows only) and the final refit (train rows only) |
| Categories with one object left out | `common.keep_classes_with_enough_objects` (`MIN_OBJECTS_PER_CLASS = 2`) |
| Accuracy and macro-F1 | every result table |
| Exp. 1: original vs expanded | parts → `analysis/exp1_original_vs_expanded.*` |
| Exp. 2: Part A vs Part B | `analysis/exp2_part_a_vs_b.png`, disagreement galleries, `summary.txt` |
| Exp. 3: few-shot (Part B), k = 1, 5, 10, 20 | `part_b.py` → `results_partB/fewshot.*`, `analysis/exp3_fewshot.png` |
| Exp. 4: MoCo v3 vs DINO, MoCo v3 vs ResNet-50 | `analysis/exp4_contrastive_vs_selfdistillation.*` |
| Exp. 5: fusion of best A + best B | `analysis/exp5_fusion.csv` |
| Per model: confusion matrix, expected vs actual pairs, UMAP, retrieval, error gallery | `analysis/models/<model>/` |
| Trade-off accuracy / speed / size | `analysis/tradeoff.png` |
| Summary table of performance and resource use | `analysis/summary_table.csv` / `.md` |
| Code split into files, settings at the top with comments, many comments | this structure |

Extras beyond the plan, from the earlier version of the code (they can be turned off):
- augmentation ablation: which single augmentation helps;
- the classifier heatmap;
- the open-set test: left-out categories used as "never seen";
- `check_dataset.py` and `find_label_errors.py`.
