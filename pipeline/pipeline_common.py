"""Shared configuration, output paths and CSV schema."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "input" / "config.txt"
CACHE_ROOT = PROJECT_ROOT / "cache"
OUTPUT_ROOT = PROJECT_ROOT / "output"
FULL_EMBEDDING_VARIANT = "r_categoryAll_evalAll"
EMBEDDING_VARIANTS = (FULL_EMBEDDING_VARIANT, "r_categoryMean_evalAll",
                      "r_categoryAll_evalMean", "r_categoryMean_evalMean")
FEATHER_ALGORITHMS = ("feather", "feather_new")
GRAPH_REDUCTIONS = ("mean", "std", "mean_std")


def parse_config_list(value):
    return [item.strip() for item in re.findall(r"\[([^\[\]]+)\]", value)]


def parse_order_list(value):
    entries = parse_config_list(value)
    if len(entries) == 1 and "," in entries[0]:
        entries = [item.strip() for item in entries[0].split(",")]
    try:
        orders = sorted({int(item) for item in entries})
    except ValueError as error:
        raise ValueError("orders must contain positive integers, e.g. [[1], [7]].") from error
    if not orders or min(orders) <= 0:
        raise ValueError("orders must contain positive integers, e.g. [[1], [7]].")
    return orders


def load_config(path):
    config = {"resolved_categories": {}, "outlier_iqr_multiplier": 1.5}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if key == "place":
            config["places"] = parse_config_list(value)
        elif key == "orders":
            config[key] = parse_order_list(value)
        elif key in ("theta_max", "high_low_percent", "outlier_iqr_multiplier"):
            config[key] = float(value)
        elif key in ("eval_points", "order", "CLIP_BUFFER_M", "NEAREST_POIS"):
            config[key] = int(value)
        else:
            tags = []
            for entry in parse_config_list(value):
                osm_key, osm_tag = entry.split("=", 1)
                tags.append({"osm_key": osm_key.strip(), "osm_tag": osm_tag.strip()})
            config["resolved_categories"][key] = tags
    if "orders" in config and "order" in config:
        raise ValueError("Use either 'orders' or the legacy 'order', not both.")
    if "orders" not in config:
        if config.get("order", 0) <= 0:
            raise ValueError("Configure positive FEATHER orders.")
        config["orders"] = list(range(1, config["order"] + 1))
    config["orders"] = sorted(set(config["orders"]))
    config["max_order"] = max(config["orders"])
    config["order"] = config["max_order"]  # backwards-compatible alias
    multiplier = config["outlier_iqr_multiplier"]
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("outlier_iqr_multiplier must be finite and positive.")
    return config


def safe_filename(place):
    return re.sub(r"[^a-zA-Z]+", "_", place).strip("_").lower()


def configured_places(config):
    places = list(config["places"])
    names = [safe_filename(p) for p in places]
    if not places or len(names) != len(set(names)) or any(not n for n in names):
        raise ValueError("Configure nonempty cities with unique normalized filenames.")
    return places


def embedding_columns(categories, orders, eval_points):
    order_values = range(1, int(orders) + 1) if isinstance(orders, (int, np.integer)) else orders
    return [f"r{r}_{category}_eval{point}_{component}"
            for r in order_values for component in ("real", "imaginary")
            for category in categories for point in range(1, eval_points + 1)]


def algorithm_names(selection):
    if selection == "both":
        return FEATHER_ALGORITHMS
    if selection not in FEATHER_ALGORITHMS:
        raise ValueError(f"Unknown FEATHER algorithm: {selection}")
    return (selection,)


def algorithm_directory(root, algorithm):
    # Preserve every existing FEATHER_new path, including legacy callers.
    if algorithm == "feather_new":
        return root
    if algorithm == "feather":
        return root / "feather"
    raise ValueError(f"Unknown FEATHER algorithm: {algorithm}")


def embedding_variant_path(place, variant, algorithm="feather_new"):
    if variant not in EMBEDDING_VARIANTS:
        raise ValueError(f"Unknown embedding variant: {variant}")
    name = safe_filename(place)
    return algorithm_directory(OUTPUT_ROOT / "FEATHER_embeddings", algorithm) / variant / name / f"{name}_feather_embeddings.csv"


def distance_summary_path(place):
    name = safe_filename(place)
    return OUTPUT_ROOT / "POI_distances" / name / f"{name}_poi_distances.csv"


def output_paths(place, algorithm="feather_new"):
    return embedding_variant_path(place, FULL_EMBEDDING_VARIANT, algorithm), distance_summary_path(place)


def graph_feature_directory(algorithm, variant):
    root = OUTPUT_ROOT / "graph_features"
    if algorithm == "baseline":
        if variant != "raw_distances":
            raise ValueError(f"Unknown baseline representation: {variant}")
        return root / "baseline"
    if variant not in EMBEDDING_VARIANTS:
        raise ValueError(f"Unknown embedding variant: {variant}")
    return algorithm_directory(root, algorithm) / variant


def graph_feature_path(algorithm, variant, reduction):
    if reduction not in GRAPH_REDUCTIONS:
        raise ValueError(f"Unknown graph reduction: {reduction}")
    return graph_feature_directory(algorithm, variant) / f"{reduction}.csv"


def variant_columns(config, variant):
    categories = list(config["resolved_categories"])
    orders, points = config["orders"], config["eval_points"]
    if variant == FULL_EMBEDDING_VARIANT:
        return embedding_columns(categories, orders, points)
    # Match the existing embedding_variants.py ordering exactly.
    if variant == "r_categoryMean_evalAll":
        return [f"r{r}_categoryMean_eval{p}_{c}" for r in orders
                for c in ("real", "imaginary") for p in range(1, points + 1)]
    if variant == "r_categoryAll_evalMean":
        return [f"r{r}_{cat}_evalMean_{c}" for r in orders
                for c in ("real", "imaginary") for cat in sorted(categories)]
    if variant == "r_categoryMean_evalMean":
        return [f"r{r}_categoryMean_evalMean_{c}" for r in orders for c in ("real", "imaginary")]
    raise ValueError(f"Unknown variant: {variant}")


def graph_columns(config, algorithm, variant, reduction):
    columns = list(config["resolved_categories"]) if algorithm == "baseline" else variant_columns(config, variant)
    if reduction == "mean_std":
        return [f"{stat}__{col}" for stat in ("mean", "std") for col in columns]
    if reduction not in GRAPH_REDUCTIONS:
        raise ValueError(f"Unknown graph reduction: {reduction}")
    return columns


def read_graph_table(path, places, expected_columns):
    table = pd.read_csv(path)
    if list(table.columns) != ["place", *expected_columns]:
        raise ValueError(f"{path}: graph feature columns do not match configuration.")
    if table["place"].isna().any() or table["place"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate city names.")
    missing = set(places) - set(table["place"])
    extra = set(table["place"]) - set(places)
    if missing or extra:
        raise ValueError(f"{path}: cohort mismatch. Missing={sorted(missing)}; extra={sorted(extra)}")
    X = table.set_index("place").loc[places].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite graph features.")
    return X


def read_retained_ids(path):
    table = pd.read_csv(path, usecols=["node_id", "feather_exclusion"], dtype={"node_id": str})
    if table["node_id"].isna().any() or table["node_id"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate node IDs.")
    excluded = table["feather_exclusion"].fillna("")
    if not excluded.isin(["", "bottom_outlier", "top_outlier", "no_neighbours"]).all():
        raise ValueError(f"{path}: unrecognized feather_exclusion values.")
    ids = table.loc[excluded.eq(""), "node_id"].tolist()
    if not ids:
        raise ValueError(f"{path}: no retained nodes.")
    return ids


def atomic_csv(table, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        table.to_csv(tmp, **kwargs)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def graph_cache_valid(config, algorithm, variant, places, sources):
    """No sidecar metadata. Check files, schema, cohort and dependency mtimes."""
    try:
        newest = max(path.stat().st_mtime_ns for path in sources)
        for reduction in GRAPH_REDUCTIONS:
            path = graph_feature_path(algorithm, variant, reduction)
            if path.stat().st_mtime_ns < newest:
                return False
            read_graph_table(path, places, graph_columns(config, algorithm, variant, reduction))
        return True
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return False


def read_node_csv(path):
    table = pd.read_csv(path, dtype={"node_id": str}, index_col="node_id")
    if not table.index.is_unique:
        raise ValueError(f"Duplicate node IDs: {path}")
    return table


def read_metadata(embedding_path):
    raise RuntimeError("Embedding metadata JSON files are no longer created. Read settings from input/config.txt instead.")
