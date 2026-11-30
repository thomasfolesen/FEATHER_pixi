"""Plot helpers for matched representation comparisons."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.learning_common import DPI, PCA_MODES

METHOD_LABELS = {"feather": "FEATHER", "feather_new": "FEATHER_new", "baseline": "Baseline"}
COLORS = {"feather": "#426b9b", "feather_new": "#2c8875", "baseline": "#767676"}
SHORT_NAMES = {"r_categoryAll_evalAll": "All / All", "r_categoryMean_evalAll": "Mean / All",
               "r_categoryAll_evalMean": "All / Mean", "r_categoryMean_evalMean": "Mean / Mean",
               "raw_distances": "Raw POI"}


def metric_grid(table, settings, metric, path, ylabel, std=None, clustering=False, limits=None, baseline_line=False):
    """Every reduction is a panel; baseline plotted once, not treated as a CF variant."""
    reductions = settings["graph_reductions"]
    modes = PCA_MODES if clustering else (None,)
    fig, axes = plt.subplots(len(reductions), len(modes), figsize=(8 * len(modes), 3.7 * len(reductions)), squeeze=False)
    embeddings = settings["embeddings"]
    algorithms = settings["algorithms"]
    groups = ["raw_distances", *embeddings]
    for i, reduction in enumerate(reductions):
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            part = table[table.graph_reduction.eq(reduction)]
            if clustering:
                part = part[part.pca_mode.eq(mode)]
            xpos = np.arange(len(groups))
            baseline = part[part.algorithm.eq("baseline")]
            if len(baseline) and metric in baseline and pd.notna(baseline.iloc[0][metric]):
                val = baseline.iloc[0][metric]
                err = baseline.iloc[0][std] if std else None
                ax.bar(xpos[0], val, yerr=err, width=.55, color=COLORS["baseline"], label="Baseline", capsize=3)
                if baseline_line:
                    ax.axhline(val, color=COLORS["baseline"], ls="--", alpha=.6, linewidth=1)
            width = .72 / max(1, len(algorithms))
            for a, algo in enumerate(algorithms):
                part_a = part[part.algorithm.eq(algo)].set_index("embedding_variant").reindex(embeddings)
                values = pd.to_numeric(part_a[metric], errors="coerce")
                positions = xpos[1:] + (a - (len(algorithms)-1)/2) * width
                mask = values.notna().to_numpy()
                if mask.any():
                    errors = pd.to_numeric(part_a[std], errors="coerce").to_numpy()[mask] if std else None
                    ax.bar(positions[mask], values.to_numpy()[mask], yerr=errors, width=width*.92,
                           color=COLORS[algo], label=METHOD_LABELS[algo], capsize=3)
            ax.set_xticks(xpos, labels=[SHORT_NAMES[g] for g in groups])
            ax.set_xlabel("Category / evaluation-point aggregation")
            ax.set_ylabel(ylabel)
            ax.set_title(reduction + (f" | {mode}" if mode else ""))
            if limits:
                ax.set_ylim(*limits)
            ax.grid(axis="y", alpha=.2)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
