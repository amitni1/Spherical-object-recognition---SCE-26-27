"""
analysis.py - STEP 4: analyse the results of both parts, make the graphs, compare them in tables.

Run after part_a.py and part_b.py. Nothing here retrains the backbones; it reads the saved embeddings and
results (fusion and the open-set test train small classifiers on the saved embeddings).

For EACH model (both parts), in workspace/analysis/models/<model>/ - using that model's best
configuration (classifier + original/expanded, chosen by k-fold dev score, never by test score):
    confusion_matrix.png     which categories are confused with which
    confusing_pairs.csv      the pairs we expected to be hard vs the pairs the model actually confused
    umap.png                 2-D map of the embeddings (UMAP; t-SNE if umap-learn is not installed)
    retrieval.png            nearest training photos of example test photos
    error_gallery.png        the misclassified test photos, most confident mistakes first
    per_class_report.csv     precision / recall / F1 per category

Across all models, in workspace/analysis/:
    summary_table.csv / .md          performance + resource use of every model (one row per model)
    tradeoff.png                     accuracy vs time per image vs model size
    exp1_original_vs_expanded.png/.csv   EXPERIMENT 1: does the expanded training set help?
    augmentation_ablation.png        which single augmentation helps / hurts
    classifier_heatmap.png           test macro-F1 of every model x classifier
    exp2_part_a_vs_b.png             EXPERIMENT 2: supervised vs self-supervised
    gallery_A_right_B_wrong.png ...  where the best A and best B models disagree
    exp3_fewshot.png                 EXPERIMENT 3: few-shot curves
    exp4_contrastive_vs_selfdistillation.csv/.png   EXPERIMENT 4: MoCo v3 vs DINO, MoCo v3 vs ResNet-50
    exp5_fusion.csv                  EXPERIMENT 5: best A + best B embeddings combined
    confusing_pairs_all_models.csv   error rate of every expected pair, for every model
    open_set.csv                     optional: can the best model reject categories it never saw?
    summary.txt                      the main findings in words

Usage:
    python analysis.py
    python analysis.py --smoke        analyse the smoke-test run
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import common
from common import log

# =====================================================================================================
# SETTINGS of the analysis
# =====================================================================================================
N_RETRIEVAL_QUERIES = 6            # test photos shown in each retrieval figure
RETRIEVAL_TOP_K = 5                # nearest training photos shown per query
N_ERRORS_IN_GALLERY = 18           # misclassified photos shown per model
UMAP_NEIGHBORS = 15                # UMAP: size of the local neighbourhood (larger = more global layout)
UMAP_MIN_DIST = 0.1                # UMAP: how tightly points may be packed
RUN_FUSION = True                  # experiment 5
FUSION_CLASSIFIER = "logreg"       # classifier for fusion; the single models are compared with the SAME one
RUN_OPEN_SET = True                # optional: left-out categories used as "never seen" objects
CONTRASTIVE_MODEL = "mocov3_resnet50"        # experiment 4: the contrastive model ...
SUPERVISED_SAME_NETWORK = "resnet50"         # ... the supervised model with the same network (ResNet-50)
PART_COLORS = {"A": "tab:blue", "B": "tab:orange"}


# =====================================================================================================
# Loading what the earlier steps saved
# =====================================================================================================
def load_part(part, smoke):
    folder = common.results_dir(part, smoke)
    if not (folder / "results.csv").exists():
        log(f"Part {part}: no results yet ({folder}) - run part_{part.lower()}.py first")
        return None
    loaded = dict(results=pd.read_csv(folder / "results.csv"),
                  predictions=pd.read_csv(folder / "test_predictions.csv"),
                  split=pd.read_csv(folder / "split.csv", index_col=0))
    for name in ("fewshot", "augmentation_ablation"):
        f = folder / f"{name}.csv"
        loaded[name] = pd.read_csv(f) if f.exists() else None
    return loaded


def best_configurations(results):
    """Best configuration of every model = highest mean k-fold DEV macro-F1 (the test set plays no role).
    Ties are broken by the simpler choice: original before expanded."""
    ordered = results.assign(_expanded=(results.version == "expanded"))
    ordered = ordered.sort_values(["model", "dev_f1_mean", "_expanded"], ascending=[True, False, True])
    return ordered.groupby("model").head(1).drop(columns="_expanded").set_index("model")


def model_meta(model_key, smoke):
    return json.loads((common.embeddings_dir(model_key, smoke) / "meta.json").read_text())


# =====================================================================================================
# Per-model analysis
# =====================================================================================================
def plot_confusion(cm, classes, title, path):
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.55), max(5, n * 0.5)))
    row_share = cm / cm.sum(1, keepdims=True).clip(min=1)                 # colour = share of the true row
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90)
    ax.set_yticks(range(n), classes)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if row_share[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusing_pairs(cm, classes, expected_pairs, model_key):
    """Error rate inside every EXPECTED pair, plus the N_AUTO_PAIRS pairs this model confuses most."""
    both_ways = cm + cm.T
    np.fill_diagonal(both_ways, 0)
    ranked = sorted(((both_ways[i, j], classes[i], classes[j]) for i in range(len(classes))
                     for j in range(i + 1, len(classes))), reverse=True)
    expected = {frozenset(p) for p in expected_pairs}
    auto = [(a, b) for n, a, b in ranked[:common.N_AUTO_PAIRS] if n > 0]
    rows = []
    for a, b in list(expected_pairs) + [p for p in auto if frozenset(p) not in expected]:
        if a not in classes or b not in classes:
            continue
        ia, ib = classes.index(a), classes.index(b)
        n_photos = cm[ia].sum() + cm[ib].sum()
        rows.append(dict(model=model_key, pair=f"{a} <-> {b}",
                         source="expected (course pair)" if frozenset((a, b)) in expected else "found (model's top confusion)",
                         in_models_top_confusions=(a, b) in auto or (b, a) in auto,
                         test_photos=int(n_photos), a_called_b=int(cm[ia, ib]), b_called_a=int(cm[ib, ia]),
                         confusion_rate=(cm[ia, ib] + cm[ib, ia]) / max(n_photos, 1)))
    return pd.DataFrame(rows)


def plot_embedding_map(X, labels, title, path):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(X)
    X = PCA(min(50, X.shape[1], len(X) - 1), random_state=common.SEED).fit_transform(X)
    try:
        import umap
        Z = umap.UMAP(n_neighbors=UMAP_NEIGHBORS, min_dist=UMAP_MIN_DIST, random_state=common.SEED).fit_transform(X)
        method = "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        Z = TSNE(perplexity=min(30, len(X) // 4), random_state=common.SEED, init="pca").fit_transform(X)
        method = "t-SNE (install umap-learn for UMAP)"
    classes = sorted(set(labels))
    cmap = plt.get_cmap("tab20" if len(classes) > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, c in enumerate(classes):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=8, color=cmap(i % cmap.N), label=c, alpha=0.8)
    ax.legend(fontsize=7, markerscale=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_title(f"{method}: {title}\n(the labels are only colours - the map is made from the embeddings alone)",
                 fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_retrieval(index, embeddings, query_rows, gallery_rows, title, path):
    """Each test photo (query) with its RETRIEVAL_TOP_K most similar TRAINING photos (cosine similarity)."""
    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)
    gallery = unit(embeddings[gallery_rows])
    k = RETRIEVAL_TOP_K
    fig, axes = plt.subplots(len(query_rows), k + 1, figsize=(2 * (k + 1), 2.25 * len(query_rows)))
    axes = np.atleast_2d(axes)
    for r, q in enumerate(query_rows):
        sims = gallery @ unit(embeddings[[q]])[0]
        top = np.argsort(-sims)[:k]
        axes[r, 0].imshow(common.square_thumbnail(index.path[q]))
        axes[r, 0].set_title(f"QUERY\n{index.label[q]}", fontsize=8, weight="bold")
        for c, j in enumerate(top, start=1):
            g = gallery_rows[j]
            axes[r, c].imshow(common.square_thumbnail(index.path[g]))
            axes[r, c].set_title(f"{index.label[g]}\ncos={sims[j]:.2f}", fontsize=7,
                                 color="green" if index.label[g] == index.label[q] else "red")
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_gallery(rows, title, path, caption, ncol=6):
    if len(rows) == 0:
        return
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.7 * nrow))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for a, (_, r) in zip(axes.ravel(), rows.iterrows()):
        a.imshow(common.square_thumbnail(r.path))
        a.set_title(caption(r), fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def analyse_model(model_key, best, predictions, index, data, train_rows, query_rows, out, smoke):
    """All per-model outputs for one model's best configuration."""
    folder = out / "models" / model_key
    folder.mkdir(parents=True, exist_ok=True)
    cfg = best.loc[model_key]
    preds = predictions[(predictions.model == model_key) & (predictions.classifier == cfg.classifier)
                        & (predictions.version == cfg.version)]
    classes = sorted(data.label.unique())
    title = f"{model_key} + {cfg.classifier} ({cfg.version}) - test macro-F1 {cfg.test_macro_f1:.3f}"

    cm = confusion_matrix(preds.true, preds.pred, labels=classes)
    plot_confusion(cm, classes, title, folder / "confusion_matrix.png")
    pd.DataFrame(classification_report(preds.true, preds.pred, labels=classes, output_dict=True, zero_division=0)
                 ).T.round(3).to_csv(folder / "per_class_report.csv")
    pairs = confusing_pairs(cm, classes, expected_pairs(data), model_key)
    pairs.to_csv(folder / "confusing_pairs.csv", index=False)

    emb, _ = common.load_embeddings(model_key, smoke)
    rows = data.index.values
    plot_embedding_map(emb["original"][rows], index.label.to_numpy(dtype=str)[rows], model_key, folder / "umap.png")
    plot_retrieval(index, emb["original"], query_rows, train_rows, f"Retrieval - {model_key}", folder / "retrieval.png")

    wrong = preds[preds.true != preds.pred].sort_values("confidence", ascending=False).head(N_ERRORS_IN_GALLERY)
    plot_gallery(wrong, f"{model_key}: misclassified test photos (most confident first)", folder / "error_gallery.png",
                 lambda r: f"true: {r.true}\npred: {r.pred} ({r.confidence:.2f})")
    return pairs


def expected_pairs(data):
    """CONFUSING_PAIRS from common.py, plus pairs from a 'pair' column in the metadata if there is one."""
    pairs = list(common.CONFUSING_PAIRS)
    if "pair_group" in data and data.pair_group.notna().any():
        for _, g in data.dropna(subset=["pair_group"]).groupby("pair_group"):
            cats = sorted(g.label.unique())
            pairs += [(a, b) for i, a in enumerate(cats) for b in cats[i + 1:]]
    present = set(data.label)
    unique = []
    for a, b in pairs:
        if a in present and b in present and {a, b} not in [set(p) for p in unique]:
            unique.append((a, b))
    return unique


# =====================================================================================================
# Cross-model comparisons
# =====================================================================================================
def summary_table(best, smoke):
    rows = []
    for model_key, cfg in best.iterrows():
        meta = model_meta(model_key, smoke)
        rows.append(dict(model=model_key, part=meta["part"], timm_name=meta["timm_name"],
                         pretraining=meta["pretraining"], best_classifier=cfg.classifier, training_set=cfg.version,
                         chosen_hyperparameters=cfg.best_params,
                         dev_macro_f1=f"{cfg.dev_f1_mean:.3f} ± {cfg.dev_f1_std:.3f}",
                         test_accuracy=round(cfg.test_accuracy, 3), test_macro_f1=round(cfg.test_macro_f1, 3),
                         params_M=round(meta["params_M"], 1), size_MB=round(meta["size_MB_fp32"], 1),
                         embed_dim=meta["embed_dim"], input_size=meta["input_size"],
                         ms_per_image=round(meta["ms_per_image"] or np.nan, 2),
                         gpu_peak_MB=round(meta["gpu_peak_MB"], 0) if meta.get("gpu_peak_MB") else None,
                         activations_MB_per_image=round(meta["activations_MB_per_image"], 1),
                         device=meta["device"]))
    return pd.DataFrame(rows).sort_values(["part", "test_macro_f1"], ascending=[True, False])


def plot_tradeoff(table, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = table.sort_values(["test_macro_f1", "ms_per_image"]).reset_index(drop=True)
    for i, r in ordered.iterrows():
        ax.scatter(r.ms_per_image, r.test_macro_f1, s=30 + 3 * r.params_M, color=PART_COLORS[r.part],
                   alpha=0.6, edgecolor="k", linewidth=0.5)
        # labels alternate above / below and left / right so neighbouring models stay readable
        dy = [14, -20, 26, -32][i % 4]
        ax.annotate(f"{r.model} ({r.params_M:.0f}M)", (r.ms_per_image, r.test_macro_f1), fontsize=7,
                    xytext=(6, dy), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.5))
    for part, color in PART_COLORS.items():
        ax.scatter([], [], color=color, label=f"Part {part}")
    ax.legend()
    ax.margins(x=0.3, y=0.2)
    ax.set_xlabel("time per image (ms, forward pass)")
    ax.set_ylabel("test macro-F1 (best configuration)")
    ax.set_title("Accuracy vs speed vs size (bubble area = number of parameters)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def experiment1_original_vs_expanded(results, out):
    """For every model and classifier: test (and dev) macro-F1 with the original vs the expanded training set."""
    wide = results.pivot_table(index=["part", "model", "classifier"], columns="version",
                               values=["dev_f1_mean", "test_macro_f1"])
    wide.columns = [f"{m}_{v}" for m, v in wide.columns]
    wide["test_gain_from_expanding"] = wide.test_macro_f1_expanded - wide.test_macro_f1_original
    wide["dev_gain_from_expanding"] = wide.dev_f1_mean_expanded - wide.dev_f1_mean_original
    wide.round(4).to_csv(out / "exp1_original_vs_expanded.csv")

    # per model: the best classifier (by dev) of each version
    best_per_version = (results.sort_values("dev_f1_mean", ascending=False)
                        .groupby(["model", "version"]).head(1).set_index(["model", "version"]))
    models = list(dict.fromkeys(results.sort_values(["part", "model"]).model))
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(models)), 4.5))
    for shift, version, hatch in [(-0.2, "original", ""), (0.2, "expanded", "//")]:
        vals = [best_per_version.loc[(m, version)].test_macro_f1 for m in models]
        ax.bar(x + shift, vals, 0.4, label=version, hatch=hatch,
               color=[PART_COLORS[common.MODELS[m]["part"]] for m in models], edgecolor="k", alpha=0.8)
    ax.set_xticks(x, models, rotation=45, ha="right")
    ax.set_ylabel("test macro-F1 (best classifier by dev)")
    ax.set_title("Experiment 1: original vs expanded training set (blue = Part A, orange = Part B)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "exp1_original_vs_expanded.png", dpi=150)
    plt.close(fig)
    return wide


def plot_classifier_heatmap(results, out):
    versions = [v for v in common.VERSIONS if v in set(results.version)]
    fig, axes = plt.subplots(1, len(versions), figsize=(6 * len(versions), 0.45 * results.model.nunique() + 2))
    axes = np.atleast_1d(axes)
    for ax, version in zip(axes, versions):
        table = results[results.version == version].pivot_table(index="model", columns="classifier",
                                                                 values="test_macro_f1")
        ax.imshow(table.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
        ax.set_yticks(range(table.shape[0]), table.index)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{table.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
        ax.set_title(f"test macro-F1 - {version} training set")
    fig.tight_layout()
    fig.savefig(out / "classifier_heatmap.png", dpi=150)
    plt.close(fig)


def plot_augmentation_ablation(ablations, out):
    table = pd.concat(ablations)
    pivot = table.pivot_table(index="model", columns="added_augmentation", values="test_macro_f1")
    order = ["none"] + [a for a in common.AUGMENTATIONS if a in pivot.columns]
    pivot = pivot[order]
    ax = pivot.plot.bar(figsize=(max(7, 1.2 * len(pivot)), 4.5), width=0.8)
    ax.set_ylabel("test macro-F1")
    ax.set_title("Which augmentation helps? Training set = original + ONE augmentation (none = original only)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out / "augmentation_ablation.png", dpi=150)
    plt.close()
    table.to_csv(out / "augmentation_ablation.csv", index=False)


def experiment2_part_a_vs_b(best, out):
    table = best.reset_index().sort_values(["part", "test_macro_f1"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.5))
    y = np.arange(len(table))
    ax.barh(y, table.test_macro_f1, color=[PART_COLORS[p] for p in table.part], alpha=0.8, edgecolor="k")
    ax.errorbar(table.dev_f1_mean, y, xerr=table.dev_f1_std, fmt="o", color="k", ms=3, capsize=3,
                label="k-fold dev F1 (mean ± std)")
    ax.set_yticks(y, [f"{m} ({c}, {v})" for m, c, v in zip(table.model, table.classifier, table.version)], fontsize=8)
    ax.set_xlabel("test macro-F1 of the best configuration (bars)")
    ax.set_xlim(0, 1)
    ax.set_title("Experiment 2: Part A (blue, supervised) vs Part B (orange, self-supervised)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "exp2_part_a_vs_b.png", dpi=150)
    plt.close(fig)


def disagreement_galleries(best, predictions, out):
    """Test photos where the best Part A model and the best Part B model (by dev score) disagree."""
    best_a = best[best.part == "A"].dev_f1_mean.idxmax()
    best_b = best[best.part == "B"].dev_f1_mean.idxmax()

    def preds_of(model_key):
        cfg = best.loc[model_key]
        p = predictions[(predictions.model == model_key) & (predictions.classifier == cfg.classifier)
                        & (predictions.version == cfg.version)]
        return p[["path", "true", "pred"]].set_index("path")
    both = preds_of(best_a).join(preds_of(best_b)[["pred"]], lsuffix="_A", rsuffix="_B")
    both["A_correct"], both["B_correct"] = both.true == both.pred_A, both.true == both.pred_B
    both.to_csv(out / "disagreements_best_A_vs_best_B.csv")
    caption = lambda r: f"true: {r.true}\nA: {r.pred_A}  B: {r.pred_B}"  # noqa: E731
    rows = both.reset_index()
    plot_gallery(rows[rows.A_correct & ~rows.B_correct].head(24), f"A right ({best_a}), B wrong ({best_b})",
                 out / "gallery_A_right_B_wrong.png", caption)
    plot_gallery(rows[~rows.A_correct & rows.B_correct].head(24), f"B right ({best_b}), A wrong ({best_a})",
                 out / "gallery_B_right_A_wrong.png", caption)
    plot_gallery(rows[~rows.A_correct & ~rows.B_correct].head(24), "Both wrong", out / "gallery_both_wrong.png", caption)
    counts = dict(both_right=int((both.A_correct & both.B_correct).sum()),
                  only_A_right=int((both.A_correct & ~both.B_correct).sum()),
                  only_B_right=int((~both.A_correct & both.B_correct).sum()),
                  both_wrong=int((~both.A_correct & ~both.B_correct).sum()))
    return best_a, best_b, counts


def experiment3_fewshot(fewshot_tables, out):
    table = pd.concat(fewshot_tables)
    table.to_csv(out / "exp3_fewshot.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for (part, model_key, clf_name, version), g in table.groupby(["part", "model", "classifier", "version"]):
        stats = g.groupby("k").test_macro_f1.agg(["mean", "std"])
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], capsize=3, color=PART_COLORS[part], alpha=0.8,
                    marker="o" if clf_name == "logreg" else "s", linestyle="--" if version == "expanded" else "-",
                    label=f"{part}: {model_key} / {clf_name} / {version}")
    ks = sorted(table.k.unique())
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("training photos per category (k)")
    ax.set_ylabel("test macro-F1 (mean ± std over seeds)")
    ax.set_title("Experiment 3: few-shot (solid = original, dashed = expanded)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "exp3_fewshot.png", dpi=150)
    plt.close(fig)


def experiment4_contrastive(best, out):
    """MoCo v3 (contrastive) vs the DINO models (self-distillation), and vs supervised ResNet-50 (same network)."""
    if CONTRASTIVE_MODEL not in best.index:
        log(f"Experiment 4 skipped: {CONTRASTIVE_MODEL} was not run (add it to MODELS_PART_B)")
        return None
    rows = []
    for model_key, cfg in best.iterrows():
        pretraining = common.MODELS[model_key]["pretraining"]
        if model_key == CONTRASTIVE_MODEL:
            group = "contrastive (MoCo v3)"
        elif model_key == SUPERVISED_SAME_NETWORK:
            group = "supervised, same network (ResNet-50)"
        elif "self-distillation" in pretraining:
            group = "self-distillation (DINO / DINOv2)"
        else:
            continue
        rows.append(dict(group=group, model=model_key, network=common.MODELS[model_key]["timm_name"],
                         pretraining=pretraining, classifier=cfg.classifier, training_set=cfg.version,
                         dev_f1_mean=cfg.dev_f1_mean, dev_f1_std=cfg.dev_f1_std,
                         test_accuracy=cfg.test_accuracy, test_macro_f1=cfg.test_macro_f1))
    table = pd.DataFrame(rows).sort_values(["group", "test_macro_f1"])
    table.round(4).to_csv(out / "exp4_contrastive_vs_selfdistillation.csv", index=False)
    colors = {"contrastive (MoCo v3)": "tab:red", "supervised, same network (ResNet-50)": "tab:blue",
              "self-distillation (DINO / DINOv2)": "tab:orange"}
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(table) + 1.5))
    y = np.arange(len(table))
    ax.barh(y, table.test_macro_f1, color=[colors[g] for g in table.group], edgecolor="k", alpha=0.8)
    ax.set_yticks(y, [f"{m}  [{g}]" for m, g in zip(table.model, table.group)], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("test macro-F1 (best configuration)")
    ax.set_title("Experiment 4: contrastive vs self-distillation vs supervised (same ResNet-50 network)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "exp4_contrastive_vs_selfdistillation.png", dpi=150)
    plt.close(fig)
    return table


def experiment5_fusion(best, results, index, smoke, out):
    """Concatenate the embeddings of the best Part A and best Part B models (each L2-normalised) and run
    FUSION_CLASSIFIER with the same k-fold protocol. Compared with each model alone, same classifier."""
    best_a = best[best.part == "A"].dev_f1_mean.idxmax()
    best_b = best[best.part == "B"].dev_f1_mean.idxmax()
    emb_a, _ = common.load_embeddings(best_a, smoke)
    emb_b, _ = common.load_embeddings(best_b, smoke)

    def unit(X):
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    fused = {name: np.hstack([unit(emb_a[name]), unit(emb_b[name])]) for name in emb_a}
    labels = index.label.to_numpy(dtype=str)
    data, _, train_rows, test_rows, folds = common.prepare_experiment_data(index)
    rows = []
    for version in common.VERSIONS:
        for model_key in (best_a, best_b):        # each alone: same classifier, already computed in the parts
            r = results[(results.model == model_key) & (results.classifier == FUSION_CLASSIFIER)
                        & (results.version == version)].iloc[0]
            rows.append(dict(method=f"{model_key} alone (Part {r.part})", version=version, dev_f1_mean=r.dev_f1_mean,
                             dev_f1_std=r.dev_f1_std, test_accuracy=r.test_accuracy, test_macro_f1=r.test_macro_f1))
        r = common.tune_and_test(FUSION_CLASSIFIER, fused, labels, train_rows, test_rows, folds, version)
        rows.append(dict(method=f"fusion: {best_a} + {best_b}", version=version, dev_f1_mean=r["dev_f1_mean"],
                         dev_f1_std=r["dev_f1_std"], test_accuracy=r["test_accuracy"],
                         test_macro_f1=r["test_macro_f1"]))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "exp5_fusion.csv", index=False)
    log("Experiment 5 - fusion:\n" + table.round(3).to_string(index=False))
    return table


def open_set_test(best, index, data, train_rows, test_rows, smoke, out):
    """Optional: photos of the LEFT-OUT categories were never trained on. Can the best model tell them
    apart from known categories? Two scores: low top probability, and far from every category's mean
    embedding (cosine). AUROC 0.5 = no better than chance, 1.0 = perfect."""
    unknown_rows = np.setdiff1d(index.index.values, data.index.values)
    if len(unknown_rows) == 0:
        log("Open-set test skipped: no left-out categories")
        return None
    model_key = best.dev_f1_mean.idxmax()
    cfg = best.loc[model_key]
    emb, _ = common.load_embeddings(model_key, smoke)
    labels = index.label.to_numpy(dtype=str)
    params = json.loads(cfg.best_params)
    X = common.training_matrix(emb, train_rows, cfg.version)
    clf = common.make_classifier(cfg.classifier, params, len(X)).fit(
        X, common.training_labels(labels, train_rows, cfg.version))

    def unit(A):
        return A / np.linalg.norm(A, axis=1, keepdims=True)
    prototypes = np.stack([unit(emb["original"][train_rows][labels[train_rows] == c]).mean(0)
                           for c in sorted(set(labels[train_rows]))])
    rows = []
    for score_name, score in [("low top probability", lambda A: -common.prediction_confidence(clf, A)),
                              ("far from every category mean", lambda A: 1 - (unit(A) @ unit(prototypes).T).max(1))]:
        known, unknown = score(emb["original"][test_rows]), score(emb["original"][unknown_rows])
        threshold = np.quantile(known, 0.95)             # keeps 95% of the known test photos
        rows.append(dict(model=model_key, classifier=cfg.classifier, score=score_name,
                         auroc=roc_auc_score(np.r_[np.zeros(len(known)), np.ones(len(unknown))], np.r_[known, unknown]),
                         unknown_photos=len(unknown_rows),
                         unknown_rejected_at_95pct_known_kept=float((unknown > threshold).mean())))
    table = pd.DataFrame(rows)
    table.to_csv(out / "open_set.csv", index=False)
    return table


# =====================================================================================================
# Main
# =====================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Step 4: analysis and comparison of Part A and Part B.")
    parser.add_argument("--smoke", action="store_true", help="analyse the smoke-test run")
    args = parser.parse_args()
    smoke = args.smoke
    out = common.work_dir(smoke) / f"analysis_split{common.SPLIT_SEED}"
    out.mkdir(parents=True, exist_ok=True)

    parts = {p: load_part(p, smoke) for p in ("A", "B")}
    parts = {p: v for p, v in parts.items() if v is not None}
    if not parts:
        raise SystemExit("No results found. Run part_a.py and part_b.py first.")
    if len(parts) == 2:
        same = parts["A"]["split"]["set"].equals(parts["B"]["split"]["set"])
        assert same, "Part A and Part B used different train/test splits - rerun both with the same settings"

    results = pd.concat([v["results"] for v in parts.values()], ignore_index=True)
    predictions = pd.concat([v["predictions"] for v in parts.values()], ignore_index=True)
    index = common.load_index(smoke)
    data, _, train_rows, test_rows, _ = common.prepare_experiment_data(index)
    best = best_configurations(results)

    # ---- summary table + trade-off ----
    table = summary_table(best, smoke)
    table.to_csv(out / "summary_table.csv", index=False)
    try:
        (out / "summary_table.md").write_text(table.to_markdown(index=False))
    except ImportError:
        (out / "summary_table.md").write_text(table.to_string(index=False))
    plot_tradeoff(table, out / "tradeoff.png")
    log("Summary (best configuration of each model, chosen by k-fold dev score):\n" +
        table[["model", "part", "best_classifier", "training_set", "dev_macro_f1", "test_accuracy",
               "test_macro_f1", "params_M", "ms_per_image"]].to_string(index=False))

    # ---- per-model analysis ----
    rng = np.random.default_rng(common.SEED)
    hard_classes = {c for p in expected_pairs(data) for c in p}
    hard_rows = [r for r in test_rows if index.label[r] in hard_classes]
    queries = list(rng.choice(hard_rows, min(len(hard_rows), N_RETRIEVAL_QUERIES // 2), replace=False)) if hard_rows else []
    queries += list(rng.choice(np.setdiff1d(test_rows, queries), N_RETRIEVAL_QUERIES - len(queries), replace=False))
    all_pairs = []
    for model_key in best.index:
        log(f"Per-model analysis: {model_key}")
        all_pairs.append(analyse_model(model_key, best, predictions, index, data, train_rows, queries, out, smoke))
    pairs = pd.concat(all_pairs)
    pairs.to_csv(out / "confusing_pairs_all_models.csv", index=False)

    # ---- experiments ----
    exp1 = experiment1_original_vs_expanded(results, out)
    plot_classifier_heatmap(results, out)
    ablations = [v["augmentation_ablation"] for v in parts.values() if v["augmentation_ablation"] is not None]
    if ablations:
        plot_augmentation_ablation(ablations, out)
    lines = [f"Models analysed: {len(best)} | categories: {data.label.nunique()} | test photos: {len(test_rows)}",
             f"Experiment 1: expanding the training set changed test macro-F1 by "
             f"{exp1.test_gain_from_expanding.mean():+.3f} on average over all model x classifier pairs "
             f"(better in {int((exp1.test_gain_from_expanding > 0).sum())} of {len(exp1)})."]
    if len(parts) == 2:
        experiment2_part_a_vs_b(best, out)
        best_a, best_b, counts = disagreement_galleries(best, predictions, out)
        lines.append(f"Experiment 2: best Part A = {best_a} (test F1 {best.loc[best_a].test_macro_f1:.3f}), "
                     f"best Part B = {best_b} (test F1 {best.loc[best_b].test_macro_f1:.3f}), chosen by dev score. "
                     f"On the test photos: {counts}.")
    fewshots = [v["fewshot"] for v in parts.values() if v["fewshot"] is not None]
    if fewshots:
        experiment3_fewshot(fewshots, out)
        lines.append("Experiment 3: few-shot curves saved in exp3_fewshot.png")
    exp4 = experiment4_contrastive(best, out)
    if exp4 is not None:
        lines.append("Experiment 4:\n" + exp4[["group", "model", "test_macro_f1"]].round(3).to_string(index=False))
    if RUN_FUSION and len(parts) == 2:
        fusion = experiment5_fusion(best, results, index, smoke, out)
        lines.append("Experiment 5 (fusion):\n" + fusion.round(3).to_string(index=False))
    if RUN_OPEN_SET:
        open_set = open_set_test(best, index, data, train_rows, test_rows, smoke, out)
        if open_set is not None:
            lines.append("Open-set (left-out categories as unknown):\n" + open_set.round(3).to_string(index=False))
    expected = pairs[pairs.source.str.startswith("expected")]
    if len(expected):
        lines.append("Expected pairs, mean confusion rate over all models (highest first):\n" +
                     expected.groupby("pair").confusion_rate.mean().sort_values(ascending=False).round(3).to_string())
    (out / "summary.txt").write_text("\n\n".join(lines))
    log("\n\n".join(lines))
    log(f"Analysis done. Everything is in {out.resolve()}")


if __name__ == "__main__":
    main()
