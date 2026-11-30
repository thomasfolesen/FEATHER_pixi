"""Cluster the same city-level representations used in supervised learning."""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, silhouette_samples, silhouette_score,
    davies_bouldin_score, calinski_harabasz_score)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.learning_common import (CLASSES, SEED, DPI, PCA_MODES, Experiment, context,
    load_features, load_accessibility, add_selection_arguments, select_experiments,
    preprocessing_model, write_json)
from pipeline.pipeline_common import atomic_csv


def fit_preprocessing(X, settings):
    pre = preprocessing_model()
    Z = pre.fit_transform(X)
    if not np.isfinite(Z).all():
        raise ValueError("Non-finite standardized city features.")
    pca = PCA(n_components=settings["pca_variance"], svd_solver="full", whiten=False)
    reduced = pca.fit_transform(Z)
    return pre, Z, pca, reduced


def fit_kmeans(values, k, seed, settings):
    if not 2 <= k < len(values) or len(np.unique(values, axis=0)) < k:
        raise ValueError(f"Cannot form {k} nonempty clusters from these city vectors.")
    model = KMeans(n_clusters=k, init="k-means++", n_init=settings["kmeans_n_init"], random_state=seed).fit(values)
    if len(np.unique(model.labels_)) != k:
        raise ValueError(f"K-means returned fewer than {k} distinct clusters.")
    return model


def make_subsamples(n, settings):
    size = int(np.floor(n * settings["subsample_fraction"]))
    if size <= settings["primary_k"]:
        raise ValueError("Too few cities for the requested stability subsamples.")
    rng = np.random.default_rng(SEED)
    return [np.sort(rng.choice(n, size=size, replace=False)) for _ in range(settings["subsample_runs"])]


def summarize_stability(table, prefix):
    scores = table["ari"].dropna().to_numpy(dtype=float)
    result = {f"{prefix}_valid_runs": len(scores), f"{prefix}_attempted_runs": len(table)}
    for name, function in (("mean", np.mean), ("std", np.std), ("median", np.median), ("min", np.min)):
        result[f"{prefix}_ari_{name}"] = float(function(scores)) if len(scores) else None
    return result


def seed_stability(values, labels, k, settings):
    rows = []
    # Twenty alternative seeds; reference seed 42 is not counted as a repeat.
    for seed in range(SEED + 1, SEED + 1 + settings["seed_runs"]):
        try:
            fitted = fit_kmeans(values, k, seed, settings)
            rows.append({"seed": seed, "ari": adjusted_rand_score(labels, fitted.labels_), "error": ""})
        except ValueError as error:
            rows.append({"seed": seed, "ari": np.nan, "error": str(error)})
    return pd.DataFrame(rows)


def subsample_stability(X, reference_labels, k, settings, subsamples):
    """Same sampled cities for all variants; refit the complete pipeline per sample."""
    rows = {mode: [] for mode in reference_labels}
    for i, indices in enumerate(subsamples, 1):
        # Fit preprocessing and PCA only once per subsample; reuse them for both branches.
        try:
            _, Z, pca, reduced = fit_preprocessing(X.iloc[indices], settings)
            spaces = {"without_pca": Z, "pca_90": reduced}
        except ValueError as error:
            for mode in rows:
                rows[mode].append({"subsample": i, "cities": len(indices), "pca_components": np.nan,
                    "ari": np.nan, "error": str(error)})
            continue
        for mode, reference in reference_labels.items():
            record = {"subsample": i, "cities": len(indices),
                      "pca_components": int(pca.n_components_) if mode == "pca_90" else 0}
            try:
                fitted = fit_kmeans(spaces[mode], k, SEED, settings)
                record.update(ari=adjusted_rand_score(reference[indices], fitted.labels_), error="")
            except ValueError as error:
                record.update(ari=np.nan, error=str(error))
            rows[mode].append(record)
    return {mode: pd.DataFrame(records) for mode, records in rows.items()}


def pca_diagnostics(Z, pca, reduced, places, folder, plots=True):
    """Shared projection for plotting both clusterings, not a second clustering input."""
    folder.mkdir(parents=True, exist_ok=True)
    # PCA(90%) can keep only one dimension. A second display component is optional.
    display_count = min(2, Z.shape[0] - 1, Z.shape[1])
    if display_count < 1:
        raise ValueError("No usable PCA display dimensions.")
    display = PCA(n_components=display_count, svd_solver="full", whiten=False)
    coordinates = display.fit_transform(Z)
    if display_count == 2 and display.explained_variance_ratio_[1] <= np.finfo(float).eps:
        coordinates = coordinates[:, :1]
    columns = [f"PC{i+1}" for i in range(reduced.shape[1])]
    atomic_csv(pd.DataFrame(reduced, index=places, columns=columns).rename_axis("place"), folder / "pca_coordinates.csv", index=True)
    ratio = pca.explained_variance_ratio_
    variance = pd.DataFrame({"component": np.arange(1, len(ratio)+1), "explained_variance_ratio": ratio,
                             "cumulative_variance_ratio": np.cumsum(ratio)})
    atomic_csv(variance, folder / "pca_variance.csv", index=False)
    atomic_csv(pd.DataFrame(coordinates, index=places, columns=[f"PC{i+1}" for i in range(coordinates.shape[1])]).rename_axis("place"),
               folder / "pca_display_coordinates.csv", index=True)
    if plots:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(variance.component, ratio * 100, label="Individual variance")
        ax.plot(variance.component, variance.cumulative_variance_ratio * 100, color="tab:orange", marker=".", label="Cumulative variance")
        ax.axhline(90, ls="--", color="grey", label="90% target")
        ax.set(xlabel="Retained principal component", ylabel="Explained variance (%)", ylim=(0, 105))
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "pca_explained_variance.png", dpi=DPI)
        plt.close(fig)
    return coordinates, display.explained_variance_ratio_[:coordinates.shape[1]]


def save_primary_plots(out, membership, values, model, coordinates, ratios, poi_mean, poi_std, labels_table, title):
    clusters = membership["cluster"].to_numpy()
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 6))
    y = coordinates[:, 1] if coordinates.shape[1] > 1 else np.zeros(len(clusters))
    for cluster in sorted(np.unique(clusters)):
        ix = np.flatnonzero(clusters == cluster)
        ax.scatter(coordinates[ix, 0], y[ix], color=colors(int(cluster) % 10), label=f"Cluster {cluster} ({len(ix)})", alpha=.8)
        # Label representative cities instead of all ~100 cities; full coordinates are saved.
        dist = np.linalg.norm(values[ix] - model.cluster_centers_[cluster], axis=1)
        representative = ix[np.argmin(dist)]
        ax.annotate(str(membership.index[representative]).split(",")[0], (coordinates[representative, 0], y[representative]),
                    xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel(f"PC1 ({ratios[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ratios[1]:.1%} variance)" if len(ratios) > 1 else "One-dimensional projection")
    if len(ratios) == 1:
        ax.set_yticks([])
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "clusters_pca.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    offset = 0
    for cluster in sorted(np.unique(clusters)):
        scores = np.sort(membership.loc[membership.cluster.eq(cluster), "silhouette"].to_numpy())
        ax.barh(np.arange(offset, offset + len(scores)), scores, height=1, color=colors(int(cluster) % 10), label=f"Cluster {cluster}")
        offset += len(scores) + 3
    ax.axvline(membership.silhouette.mean(), color="black", linestyle="--", label="Mean silhouette")
    ax.set(xlabel="Silhouette in clustering space", ylabel="Cities grouped by cluster", xlim=(-1, 1), title=title)
    ax.set_yticks([])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "silhouette_plot.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    labels_table.plot(kind="bar", stacked=True, ax=ax, color=["#c15e48", "#d0a244", "#47826c"])
    ax.set(xlabel="Cluster (arbitrary ID)", ylabel="Number of cities", title="Accessibility labels, after clustering")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out / "accessibility_label_comparison.png", dpi=DPI)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, table, label in zip(axes, (poi_mean, poi_std), ("Mean of city mean distances (m)", "Mean of city population STDs (m)")):
        table.T.plot(kind="bar", ax=ax, color=[colors(int(c) % 10) for c in table.index])
        ax.set_ylabel(label)
        ax.legend(title="Cluster", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    axes[-1].tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out / "cluster_poi_profiles.png", dpi=DPI)
    plt.close(fig)


def save_clustering(experiment, config, settings, X, accessibility, raw_mean, raw_std,
                    pre, Z, pca, values, mode, k, model, coordinates, ratios, seed_table=None,
                    subsample_table=None, plots=True):
    out = experiment.folder / "clustering" / mode / f"k_{k}"
    out.mkdir(parents=True, exist_ok=True)
    labels = model.labels_
    member = accessibility.loc[X.index].copy()
    member.insert(0, "cluster", labels)
    member["silhouette"] = silhouette_samples(values, labels)
    member["silhouette_original_space"] = silhouette_samples(Z, labels)
    atomic_csv(member, out / "cluster_membership.csv", index=True)
    group = pd.Series(labels, index=X.index, name="cluster")
    sizes = group.value_counts().sort_index().rename_axis("cluster").rename("cities")
    atomic_csv(sizes, out / "cluster_sizes.csv", index=True)
    atomic_csv(X.groupby(group).mean(), out / "cluster_feature_means.csv", index=True)
    poi_mean, poi_std = raw_mean.loc[X.index].groupby(group).mean(), raw_std.loc[X.index].groupby(group).mean()
    atomic_csv(poi_mean, out / "cluster_poi_mean.csv", index=True)
    atomic_csv(poi_std, out / "cluster_poi_std.csv", index=True)
    labels_table = pd.crosstab(group, member.accessibility_label).reindex(columns=CLASSES, fill_value=0)
    atomic_csv(labels_table, out / "accessibility_label_comparison.csv", index=True)
    # All components are already fitted; this complete pipeline accepts original city vectors.
    steps = list(pre.steps)
    if mode == "pca_90":
        steps.append(("pca", pca))
    steps.append(("kmeans", model))
    joblib.dump({"model": Pipeline(steps), "columns": list(X.columns)}, out / "model.joblib")
    result = {"task": "clustering", **experiment.metadata(config), "status": "ok", "samples": len(X),
        "pca_mode": mode, "pca_enabled": mode == "pca_90", "k": k, "seed": SEED,
        "kmeans_n_init": settings["kmeans_n_init"], "features_original": X.shape[1], "features_nonconstant": Z.shape[1],
        "clustering_dimensions": values.shape[1], "pca_components": int(pca.n_components_) if mode == "pca_90" else 0,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()) if mode == "pca_90" else None,
        "silhouette": float(member.silhouette.mean()), "silhouette_original_space": float(member.silhouette_original_space.mean()),
        "davies_bouldin": float(davies_bouldin_score(values, labels)), "calinski_harabasz": float(calinski_harabasz_score(values, labels)),
        "inertia": float(model.inertia_), "cluster_sizes": {str(i): int(n) for i, n in sizes.items()},
        "smallest_cluster": int(sizes.min()), "ari_accessibility": float(adjusted_rand_score(member.accessibility_label, labels))}
    if seed_table is not None:
        atomic_csv(seed_table, out / "stability_seeds.csv", index=False)
        result.update(summarize_stability(seed_table, "seed_stability"))
    if subsample_table is not None:
        atomic_csv(subsample_table, out / "stability_subsamples.csv", index=False)
        result.update(summarize_stability(subsample_table, "subsample_stability"))
    if k == settings["primary_k"] and plots:
        save_primary_plots(out, member, values, model, coordinates, ratios, poi_mean, poi_std, labels_table, f"{experiment.name} | {mode} | k={k}")
    write_json(result, out / "results.json")
    print(f"[DONE] {experiment.name} {mode} k={k}: silhouette={result['silhouette']:.4f}", flush=True)


def save_invalid(experiment, config, mode, k, error):
    out = experiment.folder / "clustering" / mode / f"k_{k}"
    write_json({"task": "clustering", **experiment.metadata(config), "pca_mode": mode, "k": k,
                "status": "invalid", "error": str(error)}, out / "results.json")
    print(f"[INVALID] {experiment.name} {mode} k={k}: {error}", flush=True)


def run_experiment(experiment, config, settings, accessibility, raw_mean, raw_std, subsamples, plots=True):
    X = load_features(experiment, config)
    try:
        pre, Z, pca, reduced = fit_preprocessing(X, settings)
    except ValueError as error:
        for mode in PCA_MODES:
            for k in settings["cluster_counts"]:
                save_invalid(experiment, config, mode, k, error)
        return
    spaces = {"without_pca": Z, "pca_90": reduced}
    coordinates, ratios = pca_diagnostics(Z, pca, reduced, X.index, experiment.folder / "clustering" / "pca_90", plots)
    # Main K-means fits. All k values are retained rather than auto-selecting one.
    models = {}
    for mode, values in spaces.items():
        for k in settings["cluster_counts"]:
            try:
                models[mode, k] = fit_kmeans(values, k, SEED, settings)
            except ValueError as error:
                save_invalid(experiment, config, mode, k, error)
    primary = settings["primary_k"]
    reference = {mode: models[mode, primary].labels_ for mode in PCA_MODES if (mode, primary) in models}
    subsample_tables = subsample_stability(X, reference, primary, settings, subsamples) if reference else {}
    for (mode, k), model in models.items():
        seeds = seed_stability(spaces[mode], model.labels_, k, settings) if k == primary else None
        save_clustering(experiment, config, settings, X, accessibility, raw_mean, raw_std,
                        pre, Z, pca, spaces[mode], mode, k, model, coordinates, ratios,
                        seeds, subsample_tables.get(mode) if k == primary else None, plots)


def main(baseline=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    parser.add_argument("--no-plots", action="store_true", help="Save all numeric results and models but omit PNGs.")
    args = parser.parse_args()
    config, settings = context()
    selected = select_experiments(settings, args, baseline)
    if not selected:
        return
    accessibility = load_accessibility(config)
    # These are used ONLY to describe the clusters after fitting, never in FEATHER K-means.
    raw_mean = load_features(Experiment("baseline", "raw_distances", "mean"), config)
    raw_std = load_features(Experiment("baseline", "raw_distances", "std"), config)
    subsamples = make_subsamples(len(accessibility), settings)
    for experiment in selected:
        run_experiment(experiment, config, settings, accessibility, raw_mean, raw_std, subsamples, not args.no_plots)


if __name__ == "__main__":
    main()
