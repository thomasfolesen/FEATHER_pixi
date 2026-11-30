"""Collect saved supervised and unsupervised results in one table, ignoring legacy paths."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.learning_common import EXPERIMENT_ROOT, PCA_MODES, context, experiments, read_result, summary_table
from pipeline.pipeline_common import atomic_csv


def main():
    config, settings = context()
    rows = []
    for experiment in experiments(settings):
        path = experiment.folder / "classification" / "results.json"
        if path.is_file():
            rows.append(read_result(path, experiment, config, "classification"))
        for mode in PCA_MODES:
            for k in settings["cluster_counts"]:
                path = experiment.folder / "clustering" / mode / f"k_{k}" / "results.json"
                if path.is_file():
                    result = read_result(path, experiment, config, "clustering")
                    if result.get("pca_mode") != mode or result.get("k") != k:
                        raise ValueError(f"{path}: mode/k mismatch.")
                    rows.append(result)
    if not rows:
        raise SystemExit("No current experiment results found.")
    destination = EXPERIMENT_ROOT / "summary.csv"
    atomic_csv(summary_table(rows), destination, index=False)
    print(f"Saved {len(rows)} available result rows: {destination}")


if __name__ == "__main__":
    main()
