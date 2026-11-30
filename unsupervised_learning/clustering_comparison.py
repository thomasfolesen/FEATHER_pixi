"""Compare all saved K-means configurations and city memberships; never refit."""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.learning_common import (DPI, EXPERIMENT_ROOT, PCA_MODES, context, experiments,
    load_accessibility, read_result, summary_table)
from pipeline.pipeline_common import atomic_csv
from pipeline.comparison_common import metric_grid, COLORS, METHOD_LABELS, SHORT_NAMES


def short_name(experiment):
    if experiment.algorithm == "baseline":
        return "Baseline"
    return ("F" if experiment.algorithm == "feather" else "FN") + " | " + SHORT_NAMES[experiment.embedding_variant]


def sensitivity_plots(table, settings, out):
    for reduction in settings["graph_reductions"]:
        embeddings = settings["embeddings"]
        fig, axes = plt.subplots(2, len(embeddings), figsize=(4.1*len(embeddings), 7), squeeze=False, sharex=True, sharey=True)
        for i, mode in enumerate(PCA_MODES):
            part = table[table.graph_reduction.eq(reduction) & table.pca_mode.eq(mode)]
            for j, variant in enumerate(embeddings):
                ax = axes[i, j]
                for algorithm in ["baseline", *settings["algorithms"]]:
                    match = "raw_distances" if algorithm == "baseline" else variant
                    rows = part[part.algorithm.eq(algorithm) & part.embedding_variant.eq(match)].sort_values("k")
                    ax.plot(rows.k, rows.silhouette_original_space, color=COLORS[algorithm], marker="o", label=METHOD_LABELS[algorithm])
                ax.set_title(f"{SHORT_NAMES[variant]} | {mode}", fontsize=9)
                ax.axvline(settings["primary_k"], ls=":", color="grey", lw=1)
                ax.set_xticks(settings["cluster_counts"])
                ax.grid(alpha=.2)
                ax.set_xlabel("k")
                if j == 0:
                    ax.set_ylabel("Silhouette (original space)")
        handles, names = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False)
        fig.suptitle(f"Cluster-count sensitivity | {reduction}", y=.995)
        fig.tight_layout(rect=(0,0,1,.92))
        fig.savefig(out / f"cluster_count_{reduction}.png", dpi=DPI)
        plt.close(fig)


def agreement(exps, memberships, settings, out, plots):
    rows, pca_rows = [], []
    primary = settings["primary_k"]
    for e in exps:
        for k in settings["cluster_counts"]:
            a, b = (memberships.get((e.name, mode, k)) for mode in PCA_MODES)
            if a is not None and b is not None:
                pca_rows.append({"variant": e.name, "k": k, "ari": adjusted_rand_score(a, b)})
    for reduction in settings["graph_reductions"]:
        group = sorted([e for e in exps if e.graph_reduction == reduction], key=lambda e: (e.algorithm != "baseline", e.embedding_variant, e.algorithm))
        for mode in PCA_MODES:
            for k in settings["cluster_counts"]:
                valid = [e for e in group if (e.name, mode, k) in memberships]
                matrix = np.eye(len(valid))
                for (i, a), (j, b) in itertools.combinations(enumerate(valid), 2):
                    value = adjusted_rand_score(memberships[a.name, mode, k], memberships[b.name, mode, k])
                    matrix[i,j] = matrix[j,i] = value
                    rows.append({"graph_reduction": reduction, "pca_mode": mode, "k": k,
                                 "variant_a": a.name, "variant_b": b.name, "ari": value})
                if plots and k == primary and valid:
                    fig, ax = plt.subplots(figsize=(9, 8))
                    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu")
                    labels = [short_name(e) for e in valid]
                    ax.set_xticks(range(len(valid)), labels=labels, rotation=45, ha="right", fontsize=8)
                    ax.set_yticks(range(len(valid)), labels=labels, fontsize=8)
                    for i in range(len(valid)):
                        for j in range(len(valid)):
                            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=7,
                                    color="white" if abs(matrix[i,j]) > .65 else "black")
                    ax.set_title(f"Adjusted Rand Index | {reduction} | {mode} | k={k}")
                    fig.colorbar(im, ax=ax, shrink=.75)
                    fig.tight_layout()
                    fig.savefig(out / f"cluster_agreement_{reduction}_{mode}.png", dpi=DPI)
                    plt.close(fig)
    atomic_csv(pd.DataFrame(rows, columns=["graph_reduction","pca_mode","k","variant_a","variant_b","ari"]), out / "cluster_agreement.csv", index=False)
    atomic_csv(pd.DataFrame(pca_rows, columns=["variant","k","ari"]), out / "pca_agreement.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    config, settings = context()
    accessibility = load_accessibility(config)
    out = EXPERIMENT_ROOT / "comparison" / "clustering"
    out.mkdir(parents=True, exist_ok=True)
    rows, memberships, membership_columns = [], {}, {}
    exps = experiments(settings)
    for experiment, mode, k in itertools.product(exps, PCA_MODES, settings["cluster_counts"]):
        folder = experiment.folder / "clustering" / mode / f"k_{k}"
        result = read_result(folder / "results.json", experiment, config, "clustering")
        if result.get("pca_mode") != mode or result.get("k") != k:
            raise ValueError(f"{folder}: mode/k mismatch.")
        rows.append(result)
        if result.get("status") == "invalid":
            print(f"[INVALID] {experiment.name} {mode} k={k}: {result.get('error')}")
            continue
        if result.get("status") != "ok":
            raise ValueError(f"{folder}: missing result status.")
        member = pd.read_csv(folder / "cluster_membership.csv", index_col="place")
        if not member.index.is_unique or set(member.index) != set(accessibility.index):
            raise ValueError(f"{folder}: city cohort mismatch.")
        member = member.loc[accessibility.index]
        if (result["samples"] != len(accessibility) or member.cluster.nunique() != k
                or not member.accessibility_label.equals(accessibility.accessibility_label)
                or not np.allclose(member.distance_score_m, accessibility.distance_score_m)
                or not np.array_equal(member.vertices, accessibility.vertices)):
            raise ValueError(f"{folder}: inconsistent city membership, labels or scores.")
        memberships[experiment.name, mode, k] = member.cluster.to_numpy()
        membership_columns[f"{experiment.name}__{mode}__k_{k}"] = member.cluster
    table = summary_table(rows)
    atomic_csv(table, out / "summary.csv", index=False)
    atomic_csv(pd.concat([accessibility, pd.DataFrame(membership_columns, index=accessibility.index)], axis=1),
               out / "city_membership_comparison.csv", index=True)
    agreement(exps, memberships, settings, out, not args.no_plots)
    valid = table[table.status.eq("ok")]
    primary = valid[valid.k.eq(settings["primary_k"])]
    if not args.no_plots and not primary.empty:
        for metric, ylabel, limits in [("silhouette", "Silhouette (clustering space)", (-1,1)),
            ("silhouette_original_space", "Silhouette (original standardized space)", (-1,1)),
            ("davies_bouldin", "Davies-Bouldin (lower is better)", None),
            ("calinski_harabasz", "Calinski-Harabasz (clustering space)", None),
            ("seed_stability_ari_mean", "ARI across alternative seeds", (-1,1)),
            ("subsample_stability_ari_mean", "ARI across city subsamples", (-1,1)),
            ("ari_accessibility", "ARI vs accessibility labels", (-1,1))]:
            if metric in primary:
                metric_grid(primary, settings, metric, out / f"{metric}.png", ylabel, clustering=True, limits=limits, baseline_line=True)
        sensitivity_plots(valid, settings, out)
        # One row per representation rather than repeating the PCA fit for each k.
        pca = primary[primary.pca_mode.eq("pca_90")].copy()
        atomic_csv(pca[["variant","features_original","features_nonconstant","pca_components","pca_explained_variance"]],
                   out / "pca_dimensions.csv", index=False)
        if not pca.empty:
            pca["dimensions_retained_pct"] = 100 * pca.pca_components / pca.features_nonconstant
            metric_grid(pca, settings, "dimensions_retained_pct", out / "pca_dimensions.png", "Nonconstant dimensions retained (%)", limits=(0,105))
    elif not primary.empty:
        pca = primary[primary.pca_mode.eq("pca_90")]
        atomic_csv(pca[["variant","features_original","features_nonconstant","pca_components","pca_explained_variance"]], out / "pca_dimensions.csv", index=False)
    print(f"Compared {len(rows)} clustering configurations; {len(valid)} valid, {len(rows)-len(valid)} invalid: {out}", flush=True)


if __name__ == "__main__":
    main()
