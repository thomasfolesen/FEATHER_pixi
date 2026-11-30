"""Shared experiment definitions, cohort, accessibility labels and preprocessing."""
import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from pipeline.pipeline_common import (PROJECT_ROOT, CONFIG_PATH, OUTPUT_ROOT, FEATHER_ALGORITHMS,
    EMBEDDING_VARIANTS, GRAPH_REDUCTIONS, configured_places, graph_feature_path, graph_columns,
    graph_feature_directory, read_graph_table, load_config, atomic_csv)
from pipeline.baseline_feature_calculation import read_scores

VARIANTS_PATH = PROJECT_ROOT / "input" / "variants.txt"
EXPERIMENT_ROOT = OUTPUT_ROOT / "experiments"
SEED = 42
DPI = 200
CLASSES = ["low", "medium", "high"]
PCA_MODES = ("without_pca", "pca_90")


@dataclass(frozen=True)
class Experiment:
    algorithm: str
    embedding_variant: str
    graph_reduction: str

    @property
    def name(self):
        if self.algorithm == "baseline":
            return f"baseline__{self.graph_reduction}"
        return f"{self.algorithm}__{self.embedding_variant}__{self.graph_reduction}"

    @property
    def folder(self):
        return EXPERIMENT_ROOT / self.name

    def metadata(self, config):
        return {"variant": self.name, "algorithm": self.algorithm, "embedding_variant": self.embedding_variant,
                "graph_reduction": self.graph_reduction,
                "orders": [] if self.algorithm == "baseline" else list(config["orders"])}


def read_variants(path=VARIANTS_PATH):
    raw = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, value = [p.strip() for p in line.split("=", 1)]
        if key in raw:
            raise ValueError(f"Duplicate setting {key} in {path}.")
        raw[key] = value

    def csv(key, default):
        values = [v.strip() for v in raw.get(key, default).split(",") if v.strip()]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate values for {key}.")
        return values

    settings = {
        "algorithms": csv("algorithms", ",".join(FEATHER_ALGORITHMS)),
        "embeddings": csv("embeddings", ",".join(EMBEDDING_VARIANTS)),
        "graph_reductions": csv("graph_reductions", ",".join(GRAPH_REDUCTIONS)),
        "only": csv("only", ""),
        "folds": int(raw.get("folds", 5)),
        "primary_k": int(raw.get("primary_k", 3)),
        "cluster_counts": sorted(int(k) for k in csv("cluster_counts", "2,3,4,5,6")),
        "pca_variance": float(raw.get("pca_variance", 0.90)),
        "kmeans_n_init": int(raw.get("kmeans_n_init", 20)),
        "seed_runs": int(raw.get("seed_runs", 20)),
        "subsample_runs": int(raw.get("subsample_runs", 30)),
        "subsample_fraction": float(raw.get("subsample_fraction", 0.80)),
    }
    for key, valid in (("algorithms", FEATHER_ALGORITHMS), ("embeddings", EMBEDDING_VARIANTS),
                       ("graph_reductions", GRAPH_REDUCTIONS)):
        if not settings[key] or not set(settings[key]).issubset(valid):
            raise ValueError(f"Invalid {key}: {settings[key]}")
    if settings["folds"] < 2 or settings["kmeans_n_init"] < 1:
        raise ValueError("folds >= 2 and kmeans_n_init >= 1 are required.")
    if not settings["cluster_counts"] or min(settings["cluster_counts"]) < 2 or settings["primary_k"] not in settings["cluster_counts"]:
        raise ValueError("Cluster counts must be >= 2 and include primary_k.")
    if settings["pca_variance"] != 0.90:
        raise ValueError("This experiment uses pca_90; pca_variance must be 0.90.")
    if min(settings["seed_runs"], settings["subsample_runs"]) < 1 or not 0 < settings["subsample_fraction"] < 1:
        raise ValueError("Positive stability runs and 0 < subsample_fraction < 1 required.")
    names = {e.name for e in experiments(settings)}
    if not set(settings["only"]).issubset(names):
        raise ValueError(f"Unknown experiment names in only: {set(settings['only']) - names}")
    return settings


def experiments(settings, baseline=None):
    items = [Experiment(*args) for args in product(settings["algorithms"], settings["embeddings"], settings["graph_reductions"])]
    if baseline is not False:
        base = [Experiment("baseline", "raw_distances", r) for r in settings["graph_reductions"]]
        items = base if baseline is True else items + base
    return items


def add_selection_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Ignore only= and run all configured variants for this script.")
    group.add_argument("--list", action="store_true")
    group.add_argument("--variant")
    group.add_argument("--variant-index", type=int)


def select_experiments(settings, args, baseline):
    options = experiments(settings, baseline)
    if args.list:
        for i, e in enumerate(options):
            print(f"{i}: {e.name}")
        return None
    if args.variant is not None:
        selected = [e for e in options if e.name == args.variant]
        if not selected:
            raise ValueError(f"Unknown variant for this script: {args.variant}")
        return selected
    if args.variant_index is not None:
        if not 0 <= args.variant_index < len(options):
            raise ValueError("variant-index is out of range.")
        return [options[args.variant_index]]
    if args.all or not settings["only"]:
        return options
    return [e for e in options if e.name in settings["only"]]


def load_features(experiment, config, places=None):
    places = configured_places(config) if places is None else places
    return read_graph_table(graph_feature_path(experiment.algorithm, experiment.embedding_variant, experiment.graph_reduction),
                            places, graph_columns(config, experiment.algorithm, experiment.embedding_variant, experiment.graph_reduction))


def load_accessibility(config):
    places = configured_places(config)
    scores = read_scores(graph_feature_directory("baseline", "raw_distances") / "city_accessibility.csv", places)
    # The existing target is the mean of average_distance_m over retained vertices.
    # Stable sort resolves exact ties using configured city order.
    ranked = scores["distance_score_m"].sort_values(ascending=False, kind="stable")
    labels = pd.Series(index=ranked.index, dtype=object, name="accessibility_label")
    if len(ranked) < len(CLASSES):
        raise ValueError("At least three configured cities are required.")
    for name, group in zip(CLASSES, np.array_split(np.arange(len(ranked)), len(CLASSES))):
        labels.iloc[group] = name
    return scores.assign(accessibility_label=labels.reindex(places))


def preprocessing_steps():
    return [("constant", VarianceThreshold(0.0)), ("scaler", StandardScaler())]


def preprocessing_model():
    return Pipeline(preprocessing_steps())


def write_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def summary_table(rows):
    table = pd.DataFrame(rows)
    for col in table.columns:
        if any(isinstance(x, (dict, list, tuple)) for x in table[col]):
            table[col] = table[col].map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list, tuple)) else x)
    return table


def read_result(path, experiment, config, task):
    result = json.loads(path.read_text(encoding="utf-8"))
    expected = {**experiment.metadata(config), "task": task}
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"{path}: {key} mismatch ({result.get(key)!r} != {value!r}).")
    return result


def context():
    config = load_config(CONFIG_PATH)
    return config, read_variants()
