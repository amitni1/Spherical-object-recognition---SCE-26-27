# Spherical object recognition (SCE 26-27)

Can a pretrained vision model tell a kiwi from a potato, or a gumball from a ball of plasticine, without any fine-tuning?

This deep learning project compares 11 frozen pretrained models on photos of round objects. Each model turns a photo into an embedding, and a small classifier trained on those embeddings predicts the category.

- **Part A:** 5 supervised models, pretrained with labels.
- **Part B:** 6 self-supervised models, pretrained without labels (DINO, DINOv2 and MoCo v3).

![Test macro-F1 against time per image, full images](graphs/accuracy_vs_speed.png)

## Main results

All scores are test macro-F1, averaged over five train/test splits.

- **Self-supervised models score higher.** Part B averages 99.7% on cropped images and 97.6% on full images, against 96.2% and 94.4% for Part A.
- **Cropping helps.** Cropping to the object raises the average over all models from 96.1% to 98.1%.
- **The best models are DINOv2.** DINOv2 ViT-B/14 is best on cropped images (100.0%) and DINOv2 ViT-L/14 is best on full images (99.2%).
- **Gumball and plasticine are the hardest pair**, mostly for the supervised models.
- **Five photos per category can be enough.** On full images, DINOv2 ViT-L/14 trained on five photos per category scores 97.8%, against 97.0% for ConvNeXt-B trained on all photos with the same classifier.

Each split tests only 16 physical objects, so differences of about one point are not reliable. See [Limitations](#limitations).

## Contents

- [Dataset](#dataset)
- [Method](#method)
- [Results in detail](#results-in-detail)
- [Limitations](#limitations)
- [Installation](#installation)
- [How to run](#how-to-run)
- [Code structure](#code-structure)
- [Settings](#settings)
- [Outputs](#outputs)

## Dataset

The results use the `spheres2027_v1.1` dataset, which is not included in this repository.

| | Photos | Physical objects | Categories |
|---|---:|---:|---:|
| Used for training and testing | 892 | 84 | 13 |
| Left out (only one object each) | 229 | 12 | 12 |

The 13 categories are egg, english pepper, green apple, gumball, kiwi, nesquik, orange, plasticine, pomegranate, potato, red grapefruit, red onion and tennis ball.

A category needs at least two physical objects, so that one can be used for training and another for testing. The 12 left-out categories are used as "unknown" objects in the open-set test.

Every experiment was run on two versions of the photos:

- **Full:** the original photo, including the background.
- **Cropped:** the dataset's ready-made crop around the object.

## Method

1. **Embeddings.** Every photo passes once through each frozen model, using that model's own preprocessing.
2. **Augmentation.** Each photo also gets five extra copies: mirror, 90° rotation, RGB channel shift, Gaussian blur, and random crop and scale. Only the copies of training photos are used. Validation and test photos are always originals.
3. **Split by physical object.** All photos of one object stay on the same side of the split. Each split has 68 training objects and 16 test objects.
4. **Classifiers.** Six are trained on each model's embeddings: kNN, logistic regression, SVM (RBF), random forest, a linear head and an MLP head.
5. **Tuning.** 5-fold cross-validation inside the training set, also grouped by object, chooses the hyperparameters.
6. **Testing.** The chosen classifier is retrained on the whole training set and evaluated on the test set. The configuration reported for each model is chosen by its validation score, never by its test score.

The whole process was repeated for five split seeds: 7, 10, 13, 27 and 42.

## Results in detail

The graphs use short model names. "22k" means the model was first pretrained on ImageNet-22k, and "+ reg" means DINOv2 with registers.

### All models

Test macro-F1 in %, mean ± standard deviation over the five splits. Each split uses the classifier and training set that scored best in validation. Time is the GPU forward pass per full image.

| Model | Name in the code | Part | Cropped | Full | Parameters | Time per image |
|---|---|:-:|---:|---:|---:|---:|
| DINOv2 ViT-B/14 | `dinov2_vitb14` | B | **100.0 ± 0.0** | 98.8 ± 1.1 | 85.7M | 9.3 ms |
| DINOv2 ViT-L/14 | `dinov2_vitl14` | B | 99.9 ± 0.3 | **99.2 ± 1.0** | 303.2M | 32.5 ms |
| DINOv2 ViT-B/14 + reg | `dinov2_vitb14_reg` | B | 99.8 ± 0.4 | 99.0 ± 0.6 | 85.7M | 8.9 ms |
| DINOv2 ViT-S/14 | `dinov2_vits14` | B | 99.8 ± 0.4 | 97.5 ± 1.2 | 21.6M | 2.7 ms |
| DINO ViT-S/16 | `dino_vits16` | B | 99.8 ± 0.4 | 95.5 ± 2.3 | 21.7M | 2.1 ms |
| MoCo v3 ResNet-50 | `mocov3_resnet50` | B | 98.8 ± 1.6 | 95.3 ± 1.8 | 23.5M | 1.9 ms |
| Swin-B (22k) | `swin_base_22k` | A | 97.7 ± 2.6 | 95.3 ± 3.3 | 86.7M | 8.0 ms |
| ConvNeXt-B (22k) | `convnext_base_22k` | A | 97.5 ± 3.6 | 97.6 ± 3.1 | 87.6M | 7.6 ms |
| ConvNeXt-T | `convnext_tiny` | A | 96.3 ± 0.8 | 95.3 ± 1.0 | 27.8M | 2.8 ms |
| ResNet-50 | `resnet50` | A | 95.8 ± 3.0 | 91.6 ± 2.1 | 23.5M | 1.9 ms |
| EfficientNet-B0 | `efficientnet_b0` | A | 93.8 ± 3.7 | 92.1 ± 3.1 | 4.0M | 0.9 ms |

The two groups also differ in architecture and pretraining data, so their averages do not isolate the effect of labels. A closer comparison is MoCo v3 against the supervised ResNet-50, which share the same network. MoCo v3 scores 98.8% against 95.8% on cropped images, and 95.3% against 91.6% on full images.

### Every model with every classifier

These tables show each classifier separately, always trained with augmentation. Their best cells can be higher than the scores above, because the dark cells mark the best **test** score, while the table above picks the classifier by validation score.

**Full images**

![Part A, full images: macro-F1 and accuracy of every model and classifier](graphs/table_part_a_full.png)

![Part B, full images: macro-F1 and accuracy of every model and classifier](graphs/table_part_b_full.png)

**Cropped images**

![Part A, cropped images: macro-F1 and accuracy of every model and classifier](graphs/table_part_a_cropped.png)

![Part B, cropped images: macro-F1 and accuracy of every model and classifier](graphs/table_part_b_cropped.png)

For every model, the best score comes from logistic regression, the linear head or the MLP head, sometimes tied with another classifier. kNN, SVM and random forest are usually weaker.

### Time, size and memory

![Time per photo, model size and peak GPU memory of every model](graphs/time_size_memory.png)

DINOv2 ViT-L/14 is the most accurate model on full images, but also by far the slowest and largest. DINOv2 ViT-S/14 is about 12 times faster and scores 1.7 points lower.

### What the models confuse

The next graphs compare the chosen model of each part, meaning the one with the best validation score. Part A is ConvNeXt-B (22k) on both image types. Part B is DINOv2 ViT-L/14 on full images and DINOv2 ViT-B/14 on cropped images.

![Confusion matrices of the chosen models, full images](graphs/confusion_matrices_full.png)

![Confusion matrices of the chosen models, cropped images](graphs/confusion_matrices_cropped.png)

Over the five splits together, the supervised model makes 16 errors in 873 predictions on full images and 18 on cropped images. The self-supervised model makes 6 and 0. Most of the supervised errors are on gumball and plasticine.

![F1 per category for the chosen models, full images](graphs/f1_per_category.png)

### Error analysis

![Hard photos the chosen models got right, and photos they got wrong](graphs/error_analysis.png)

Seven of the supervised model's 16 errors on full images come from a single yellow plasticine ball.

![Photos where the chosen models disagree](graphs/a_vs_b_disagreements.png)

The two models fail on different photos. Only one photo fooled both.

### Embedding maps (UMAP)

![UMAP of the embeddings of the chosen models, full images](graphs/umap_embeddings.png)

Each dot is a photo, and photos the model sees as similar land close together. Gumball and plasticine overlap for ConvNeXt-B, and sit next to each other but apart for DINOv2 ViT-L/14. The axes have no units, and distances between far-apart clusters are not exact.

### Most similar photos (retrieval)

![Test photos and their five nearest training photos](graphs/retrieval.png)

The nearest training photos almost always show the right category in these examples. They often share the background too, which suggests that the embeddings also capture the scene and not only the object.

### Augmentation

![Effect of each augmentation on its own, full images](graphs/single_augmentations.png)

Each augmentation on its own changes the average by less than one point. Rotation is the only one that helps Part B in all five splits. Adding all five together raised test macro-F1 by 0.6 points on average over all models and classifiers, on both full and cropped images.

### Few-shot learning

![Few-shot macro-F1 against training photos per category, full images](graphs/few_shot.png)

With a single training photo per category, DINOv2 ViT-L/14 already reaches 84.7% on full images, while MoCo v3 reaches 44.3%. With five photos, DINOv2 ViT-L/14 reaches 97.8%. Each photo also contributes its five augmented copies.

### Fusion

![Fusion of the best Part A and Part B embeddings, full images](graphs/fusion.png)

Joining the embeddings of ConvNeXt-B and DINOv2 ViT-L/14 gives 99.8% on the test set, against 99.6% for DINOv2 alone. In validation the order is reversed (98.4% against 98.7%), so fusion is not clearly better.

### Unknown categories (open-set test)

![Open-set detection on full and cropped images](graphs/open_set.png)

The open-set test checks whether photos from the 12 left-out categories can be recognised as unknown, using the distance to the nearest category average. If 95% of known photos are kept, 70% of unknown photos are rejected on full images and 87% on cropped images.

The two rows use different models, so the gap cannot be credited to cropping alone.

## Limitations

- **Few test objects.** Each split tests 16 objects, photographed several times each. A score of 100% means no mistakes on those objects, not that the task is solved.
- **Overlapping splits.** The five splits draw from the same 84 objects, so they are not independent, and the standard deviations probably understate the real uncertainty.
- **One expected pair is untested.** Ping-pong ball vs egg could not be evaluated, because the dataset has only one ping-pong ball.

## Installation

[`Depression.yaml`](Depression.yaml) is the conda environment for this project: Windows, Python 3.13 and PyTorch with CUDA 12.6. The CUDA builds come from PyTorch's own package index, so set it before creating the environment. In the Anaconda Prompt:

```bat
git clone <repository-url>
cd <repository-folder>
set PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu126
conda env create -f Depression.yaml
conda activate Depression
```

On Linux or macOS, the file will not work as it is, because it pins Windows packages. Create a Python 3.13 environment and install the main packages instead:

```bash
pip install torch torchvision timm scikit-learn pandas matplotlib umap-learn tabulate
```

The code uses a CUDA GPU if there is one, then Apple MPS, then the CPU. Model weights are downloaded on the first run.

## How to run

Run the steps in order from the repository folder:

```bat
python check_dataset.py "C:\path\to\dataset"
python extract_embeddings.py --data "C:\path\to\dataset"
python part_a.py
python part_b.py
python analysis.py
```

| Step | What it does |
|---|---|
| `check_dataset.py` | Checks that the dataset is read correctly and that no object is in both train and test |
| `extract_embeddings.py` | Computes the embeddings of every model (once; later runs reuse them) |
| `part_a.py` | Runs the supervised experiments |
| `part_b.py` | Runs the self-supervised experiments, including few-shot |
| `analysis.py` | Makes the tables, graphs and comparisons |

Point the dataset path at the **top folder**, the one that contains `images` and the metadata CSV. Cropped images are only available this way. If you point it at the `images` folder, the code uses full photos and reads the object from the file name (`tennis_ball_o0016_02.jpg` is object `o0016`).

Useful options:

- `--models resnet50,convnext_tiny` runs only some models (step 1 and both parts).
- `--force` recomputes saved embeddings (step 1).
- `--smoke` tests the pipeline with random weights and writes to `workspace_smoke`. Its scores mean nothing.

### Reproducing the results above

In `common.py`:

1. Set `IMAGE_COLUMN` to `"crop_file"` for cropped images or `"file"` for full images.
2. Give each image type its own `WORK_DIR`, such as `workspace_cropped` and `workspace_full`. Otherwise the second run overwrites the first.
3. Run `extract_embeddings.py` once per image type.
4. For each `SPLIT_SEED` in 7, 10, 13, 27 and 42, run `part_a.py`, `part_b.py` and `analysis.py`. The embeddings are reused.

The graphs in this README were made from the averages of those ten runs, except the retrieval examples, which come from split 27, and the UMAP, which shows all 892 photos. `analysis.py` makes its own graphs for one split at a time.

## Code structure

```text
├── common.py               shared settings and helpers (imported by the other steps)
├── extract_embeddings.py   step 1: augmentations and embeddings of every model
├── part_a.py               step 2: supervised models
├── part_b.py               step 3: self-supervised models and few-shot
├── analysis.py             step 4: per-model analysis and all comparisons
├── check_dataset.py        dataset summary and leakage check, run before step 1
├── check_leakage.py        independent leakage check of every saved split.csv
├── check_photos.py         checks a student's photos before upload (messages in Hebrew)
├── find_label_errors.py    finds suspicious labels and near-duplicate photos
├── pick_quiz_photos.py     picks random photos per category for a human quiz
├── Depression.yaml         conda environment
├── results_partA.zip       results of an earlier run on dataset v1.0
├── results_partB.zip       results of an earlier run on dataset v1.0
├── images/                 graphs used in this README
└── README.md
```

The two zip files come from an older dataset version and a different split, so their numbers do not match the tables above.

Running the optional tools:

```bat
python check_leakage.py workspace
python check_photos.py my_photos
python find_label_errors.py dinov2_vitb14 convnext_base_22k
python pick_quiz_photos.py "C:\path\to\dataset\images"
```

`find_label_errors.py` needs the embeddings from step 1.

## Settings

| What | Where |
|---|---|
| Dataset and output folders | `common.py`: `DATA_DIR` (or `--data`), `WORK_DIR` |
| Cropped or full images | `common.py`: `IMAGE_COLUMN` |
| Minimum objects per category | `common.py`: `MIN_OBJECTS_PER_CLASS` |
| Which objects are in the test set | `common.py`: `SPLIT_SEED` |
| Test share and number of folds | `common.py`: `TEST_FRACTION`, `K_FOLDS` |
| Which models run | `common.py`: `MODELS_PART_A`, `MODELS_PART_B` (add new ones to `MODELS`) |
| Augmentations and their strength | `common.py`: `AUGMENTATIONS`, `AUG_SETTINGS` |
| Classifiers and hyperparameter grids | `common.py`: `CLASSIFIERS`, `PARAM_GRIDS`, `RF_TREES`, `HEAD_EPOCHS` |
| Expected confusing pairs | `common.py`: `CONFUSING_PAIRS` |
| Few-shot photo counts, seeds and classifiers | `part_b.py`: `FEWSHOT_K`, `FEWSHOT_SEEDS`, `FEWSHOT_CLASSIFIERS` |
| Augmentation ablation on or off | `part_a.py`, `part_b.py`: `RUN_AUGMENTATION_ABLATION` |
| Fusion, open-set, retrieval and gallery settings | top of `analysis.py` |
| GPU out of memory | `common.py`: lower `FORWARD_CHUNK` (32, 16, 8) |
| Windows worker errors | `common.py`: `NUM_WORKERS = 0` |

Changing the split, folds, classifiers or grids does not require new embeddings. Changing the image type, `PRE_RESIZE` or the augmentations does, and so does changing a model's definition. Run step 1 again with `--data`, and it recomputes only what changed.

## Outputs

Everything is written to `WORK_DIR` (`workspace/` by default). `<seed>` is the value of `SPLIT_SEED`.

| Path | Contents |
|---|---|
| `image_index.csv`, `model_costs.csv`, `augmentation_examples.png` | Image list, cost of each model, augmentation examples |
| `embeddings/<model>/` | Saved embeddings and `meta.json` |
| `results_partA_split<seed>/`, `results_partB_split<seed>/` | Scores, test predictions, the split, left-out categories and the augmentation ablation; few-shot results in Part B |
| `analysis_split<seed>/` | Summary table, `summary.txt`, and the graphs and tables of experiments 1 to 5 and the open-set test |
| `analysis_split<seed>/models/<model>/` | Confusion matrix, confusing pairs, UMAP, retrieval examples, error gallery and per-class report |

<details>
<summary><b>Where each experiment is in the code</b></summary>

| Experiment | Code | Output |
|---|---|---|
| 1. Original vs expanded training set | `common.run_classifier_experiments` | `exp1_original_vs_expanded.*` |
| 2. Part A vs Part B | `analysis.experiment2_part_a_vs_b`, `disagreement_galleries` | `exp2_part_a_vs_b.png`, `gallery_*.png` |
| 3. Few-shot with 1, 5, 10 and 20 photos (Part B) | `common.run_fewshot` | `fewshot.*`, `exp3_fewshot.*` |
| 4. MoCo v3 vs DINO models and ResNet-50 | `analysis.experiment4_contrastive` | `exp4_contrastive_vs_selfdistillation.*` |
| 5. Fusion of the best Part A and Part B models | `analysis.experiment5_fusion` | `exp5_fusion.csv` |
| Extra: effect of each augmentation | `common.run_augmentation_ablation` | `augmentation_ablation.*` |
| Extra: unknown categories | `analysis.open_set_test` | `open_set.csv` |

</details>
