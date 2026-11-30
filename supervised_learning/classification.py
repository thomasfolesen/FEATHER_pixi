"""Logistic regression on precomputed FEATHER city vectors; baseline shares this evaluator."""
import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.learning_common import (CLASSES, SEED, DPI, context, load_features, load_accessibility,
    add_selection_arguments, select_experiments, preprocessing_steps, write_json)
from pipeline.pipeline_common import atomic_csv

METRICS = ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "roc_auc_ovr")


def build_model():
    return Pipeline([*preprocessing_steps(), ("logreg", LogisticRegression(max_iter=5000, random_state=SEED))])


def fold_metrics(y_true, y_pred, probabilities):
    encoded = [CLASSES.index(value) for value in y_true]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc_score(encoded, probabilities, multi_class="ovr", labels=list(range(len(CLASSES)))),
    }


def save_plots(y, predicted, probabilities, final_model, columns, out, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y, predicted, labels=CLASSES), display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(xlabel="Predicted accessibility", ylabel="True accessibility", title=title)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=DPI)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, name in enumerate(CLASSES):
        RocCurveDisplay.from_predictions((np.asarray(y) == name).astype(int), probabilities[:, i], name=name, ax=ax)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=DPI)
    plt.close(fig)
    kept = np.asarray(columns)[final_model.named_steps["constant"].get_support()]
    importance = np.max(np.abs(final_model.named_steps["logreg"].coef_), axis=0)
    top = np.argsort(importance)[-min(20, len(importance)):]
    fig, ax = plt.subplots(figsize=(9, max(4, len(top) * 0.32)))
    ax.barh(np.arange(len(top)), importance[top])
    ax.set_yticks(np.arange(len(top)), labels=kept[top], fontsize=7)
    ax.set(xlabel="Maximum absolute logistic-regression coefficient", title=title)
    fig.tight_layout()
    fig.savefig(out / "top_coefficients.png", dpi=DPI)
    plt.close(fig)


def run_experiment(experiment, config, accessibility, folds, splits, plots=True):
    out = experiment.folder / "classification"
    out.mkdir(parents=True, exist_ok=True)
    X = load_features(experiment, config)
    y = accessibility.loc[X.index, "accessibility_label"].to_numpy()
    predicted = np.empty(len(y), dtype=object)
    probabilities = np.zeros((len(y), len(CLASSES)))
    fold_of = np.zeros(len(y), dtype=int)
    rows = []
    for fold_number, (train, test) in enumerate(splits, 1):
        model = build_model().fit(X.iloc[train], y[train])
        class_order = [list(model.classes_).index(name) for name in CLASSES]
        probabilities[test] = model.predict_proba(X.iloc[test])[:, class_order]
        predicted[test] = model.predict(X.iloc[test])
        fold_of[test] = fold_number
        rows.append({"fold": str(fold_number), "cities": len(test), **fold_metrics(y[test], predicted[test], probabilities[test])})
    log = pd.DataFrame(rows)
    means = log[list(METRICS)].mean().to_dict()
    stds = log[list(METRICS)].std(ddof=0).to_dict()
    pooled = fold_metrics(y, predicted, probabilities)
    log = pd.concat([log, pd.DataFrame([{"fold": "mean", "cities": len(y), **means},
        {"fold": "std", "cities": len(y), **stds}, {"fold": "pooled", "cities": len(y), **pooled}])], ignore_index=True)
    atomic_csv(log, out / "results_log.csv", index=False)
    predictions = pd.DataFrame({"distance_score_m": accessibility.loc[X.index, "distance_score_m"],
        "true": y, "predicted": predicted, **{f"probability_{name}": probabilities[:, i] for i, name in enumerate(CLASSES)},
        "fold": fold_of, "correct": predicted == y}, index=X.index)
    atomic_csv(predictions, out / "predictions.csv", index=True)
    (out / "classification_report.txt").write_text(classification_report(y, predicted, labels=CLASSES, zero_division=0), encoding="utf-8")
    # This model uses all cities for future predictions; all reported test metrics are OOF.
    final_model = build_model().fit(X, y)
    joblib.dump({"model": final_model, "columns": list(X.columns), "classes": CLASSES}, out / "model.joblib")
    if plots:
        save_plots(y, predicted, probabilities, final_model, list(X.columns), out, experiment.name)
    result = {"task": "classification", **experiment.metadata(config), "samples": len(y), "features": X.shape[1],
        "features_nonconstant_final": int(final_model.named_steps["constant"].get_support().sum()), "folds": folds,
        **{f"{key}_mean": float(val) for key, val in means.items()}, **{f"{key}_std": float(val) for key, val in stds.items()},
        **{f"{key}_pooled": float(val) for key, val in pooled.items()},
        **{f"f1_{name}": float(score) for name, score in zip(CLASSES, f1_score(y, predicted, labels=CLASSES, average=None, zero_division=0))},
        "class_counts": {name: int((y == name).sum()) for name in CLASSES}, "seed": SEED}
    write_json(result, out / "results.json")
    print(f"[DONE] {experiment.name}: macro F1={means['f1_macro']:.4f}", flush=True)
    return result


def main(baseline=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    config, settings = context()
    selected = select_experiments(settings, args, baseline)
    if not selected:
        return
    accessibility = load_accessibility(config)
    y = accessibility["accessibility_label"].to_numpy()
    folds = settings["folds"]
    if min(int((y == label).sum()) for label in CLASSES) < folds:
        raise ValueError(f"Every accessibility class must contain at least {folds} cities.")
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    for experiment in selected:
        run_experiment(experiment, config, accessibility, folds, splits, not args.no_plots)


if __name__ == "__main__":
    main()
