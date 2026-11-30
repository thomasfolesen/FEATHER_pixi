"""Compare the saved supervised experiments; never train models."""
import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.learning_common import (EXPERIMENT_ROOT, CLASSES, context, experiments, load_accessibility,
    read_result, summary_table)
from pipeline.pipeline_common import atomic_csv
from pipeline.comparison_common import metric_grid
from supervised_learning.classification import METRICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    config, settings = context()
    accessibility = load_accessibility(config)
    results, reference_folds = [], None
    all_predictions = accessibility.copy()
    for experiment in experiments(settings):
        folder = experiment.folder / "classification"
        result = read_result(folder / "results.json", experiment, config, "classification")
        predictions = pd.read_csv(folder / "predictions.csv", index_col="place")
        if not predictions.index.is_unique or set(predictions.index) != set(accessibility.index):
            raise ValueError(f"{folder}: city cohort differs from the shared accessibility table.")
        predictions = predictions.loc[accessibility.index]
        if (result["samples"] != len(accessibility) or result["folds"] != settings["folds"]
                or not predictions.true.equals(accessibility.accessibility_label.rename("true"))
                or not np.allclose(predictions.distance_score_m, accessibility.distance_score_m)):
            raise ValueError(f"{folder}: labels, scores, or fold count differ.")
        folds = predictions["fold"].to_numpy()
        if reference_folds is None:
            reference_folds = folds
        elif not np.array_equal(folds, reference_folds):
            raise ValueError(f"{folder}: CV fold membership differs between experiments.")
        results.append(result)
        all_predictions[experiment.name] = predictions.predicted
    out = EXPERIMENT_ROOT / "comparison" / "classification"
    out.mkdir(parents=True, exist_ok=True)
    table = summary_table(results)
    atomic_csv(table, out / "summary.csv", index=False)
    all_predictions["fold"] = reference_folds
    atomic_csv(all_predictions, out / "city_predictions_comparison.csv", index=True)
    if not args.no_plots:
        for metric in METRICS:
            metric_grid(table, settings, f"{metric}_mean", out / f"{metric}.png", f"{metric} (fold mean ± SD)",
                        std=f"{metric}_std", limits=(0, max(1.05, (table[f'{metric}_mean'] + table[f'{metric}_std']).max()+.03)), baseline_line=True)
        for label in CLASSES:
            metric_grid(table, settings, f"f1_{label}", out / f"f1_{label}.png", f"Pooled out-of-fold F1: {label}", limits=(0, 1.05))
    print(f"Compared {len(results)} classification experiments: {out}", flush=True)


if __name__ == "__main__":
    main()
