"""
part_a.py - STEP 2: the experiments of PART A (supervised models: pretrained with labels on ImageNet).

What it does, in order:
  1. makes sure every Part A model has its embeddings (extract_embeddings.py); missing ones are computed
     now, so this file also runs end to end on its own;
  2. leaves out categories with too few physical objects, splits TRAIN / TEST by physical object and
     builds K_FOLDS folds (fit / dev) inside TRAIN;
  3. EXPERIMENT 1 - original vs expanded training set: for every model x classifier, k-fold chooses the
     hyperparameters, then the classifier is retrained on the whole train set and tested once on the test
     set - once with the original photos only, once with the augmented copies added (fit rows only);
  4. optional detail: which single augmentation helps or hurts (augmentation ablation);
  5. optional: few-shot (the plan runs few-shot in Part B only; set RUN_FEWSHOT = True to compare).

Results go to workspace/results_partA/. Graphs and the comparison with Part B are made by analysis.py.

Usage:
    python part_a.py --data "C:\\path\\to\\dataset"         (--data only needed if embeddings are missing)
    python part_a.py --models resnet50,convnext_tiny        only these models (quick tests)
    python part_a.py --data "..." --smoke                   random weights, pipeline test only
"""
import argparse

import common
from common import log

# =====================================================================================================
# SETTINGS of Part A (shared settings - split, k-fold, grids, models - are in common.py)
# =====================================================================================================
PART = "A"
CLASSIFIERS = common.CLASSIFIERS          # all six; remove names here to skip classifiers in Part A only
RUN_AUGMENTATION_ABLATION = True          # which augmentation helps / hurts (fast: embeddings are saved)
ABLATION_CLASSIFIER = "logreg"            # classifier used for the ablation
RUN_FEWSHOT = False                       # the plan does few-shot in Part B only
FEWSHOT_K = [1, 5, 10, 20]                # photos per category
FEWSHOT_SEEDS = 5                         # random draws of the k photos (mean ± std)
FEWSHOT_CLASSIFIERS = ["logreg", "knn"]


def main():
    parser = argparse.ArgumentParser(description="Step 2: Part A experiments (supervised models).")
    parser.add_argument("--data", default=None, help="dataset folder (needed only if embeddings are missing)")
    parser.add_argument("--models", default=None, help="comma-separated Part A model keys (default: MODELS_PART_A)")
    parser.add_argument("--smoke", action="store_true", help="random-weight embeddings (pipeline test only)")
    args = parser.parse_args()

    models = common.parse_model_list(args.models, PART) if args.models else common.models_of_part(PART)
    common.set_seed()
    log(f"PART {PART} | models={models} | classifiers={CLASSIFIERS} | {common.K_FOLDS}-fold CV")

    # 1. embeddings (computed once; reused if already saved)
    from extract_embeddings import ensure_embeddings
    ensure_embeddings(models, args.data, args.smoke)

    # 2 + 3. split, k-fold and experiment 1 (original vs expanded)
    results = common.run_classifier_experiments(PART, models, CLASSIFIERS, args.smoke)

    # 4. which augmentation helps / hurts
    if RUN_AUGMENTATION_ABLATION and ABLATION_CLASSIFIER in CLASSIFIERS:
        common.run_augmentation_ablation(PART, models, results, ABLATION_CLASSIFIER, args.smoke)

    # 5. optional few-shot
    if RUN_FEWSHOT:
        common.run_fewshot(PART, models, results, FEWSHOT_K, FEWSHOT_SEEDS,
                           [c for c in FEWSHOT_CLASSIFIERS if c in CLASSIFIERS], args.smoke)

    log(f"Part {PART} done. Results in {common.results_dir(PART, args.smoke).resolve()}. "
        f"Next: part_b.py, then analysis.py")


if __name__ == "__main__":
    main()
