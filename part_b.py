"""
part_b.py - STEP 3: the experiments of PART B (self-supervised and contrastive models: pretrained
WITHOUT labels - DINO, DINOv2 (self-distillation) and MoCo v3 (contrastive)).

What it does, in order:
  1. makes sure every Part B model has its embeddings (extract_embeddings.py); missing ones are computed
     now, so this file also runs end to end on its own;
  2. the SAME train / test split and the SAME k-fold as Part A (both come from common.py), so the two
     parts are compared on exactly the same photos;
  3. EXPERIMENT 1 - original vs expanded training set: for every model x classifier, k-fold chooses the
     hyperparameters, then the classifier is retrained on the whole train set and tested once on the test
     set - once with the original photos only, once with the augmented copies added (fit rows only);
  4. optional detail: which single augmentation helps or hurts (augmentation ablation);
  5. EXPERIMENT 3 - few-shot: train with only 1, 5, 10 and 20 photos per category.

Results go to workspace/results_partB/. Graphs, Part A vs Part B (experiment 2), MoCo vs DINO / ResNet-50
(experiment 4) and fusion (experiment 5) are made by analysis.py.

Usage:
    python part_b.py --data "C:\\path\\to\\dataset"         (--data only needed if embeddings are missing)
    python part_b.py --models dino_vits16,dinov2_vits14     only these models (quick tests)
    python part_b.py --data "..." --smoke                   random weights, pipeline test only
"""
import argparse

import common
from common import log

# =====================================================================================================
# SETTINGS of Part B (shared settings - split, k-fold, grids, models - are in common.py)
# =====================================================================================================
PART = "B"
CLASSIFIERS = common.CLASSIFIERS          # all six; remove names here to skip classifiers in Part B only
RUN_AUGMENTATION_ABLATION = True          # which augmentation helps / hurts (fast: embeddings are saved)
ABLATION_CLASSIFIER = "logreg"            # classifier used for the ablation
RUN_FEWSHOT = True                        # experiment 3
FEWSHOT_K = [1, 5, 10, 20]                # photos per category
FEWSHOT_SEEDS = 5                         # random draws of the k photos (mean ± std)
FEWSHOT_CLASSIFIERS = ["logreg", "knn"]   # classifiers used in few-shot


def main():
    parser = argparse.ArgumentParser(description="Step 3: Part B experiments (self-supervised / contrastive models).")
    parser.add_argument("--data", default=None, help="dataset folder (needed only if embeddings are missing)")
    parser.add_argument("--models", default=None, help="comma-separated Part B model keys (default: MODELS_PART_B)")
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

    # 5. experiment 3: few-shot
    if RUN_FEWSHOT:
        common.run_fewshot(PART, models, results, FEWSHOT_K, FEWSHOT_SEEDS,
                           [c for c in FEWSHOT_CLASSIFIERS if c in CLASSIFIERS], args.smoke)

    log(f"Part {PART} done. Results in {common.results_dir(PART, args.smoke).resolve()}. Next: analysis.py")


if __name__ == "__main__":
    main()
