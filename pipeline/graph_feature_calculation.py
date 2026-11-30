"""Pool node embeddings into reusable city-level mean, population STD and mean_std."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from pipeline.pipeline_common import (CONFIG_PATH, EMBEDDING_VARIANTS, FEATHER_ALGORITHMS,
    algorithm_names, configured_places, embedding_variant_path, distance_summary_path,
    read_retained_ids, graph_feature_path, graph_cache_valid, variant_columns, atomic_csv, load_config)

CHUNK_SIZE = 2000


def pool_city(path, expected_columns=None, expected_ids=None):
    header = list(pd.read_csv(path, nrows=0).columns)
    if not header or header[0] != "node_id" or len(header) < 2:
        raise ValueError(f"{path}: expected node_id and feature columns.")
    columns = header[1:]
    if expected_columns is not None and columns != expected_columns:
        raise ValueError(f"{path}: embedding columns do not match configuration.")
    count, mean, m2 = 0, np.zeros(len(columns)), np.zeros(len(columns))
    seen = set()
    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, dtype={"node_id": str}):
        ids = chunk["node_id"]
        if ids.isna().any() or ids.duplicated().any() or seen.intersection(ids):
            raise ValueError(f"{path}: missing or duplicate node IDs.")
        seen.update(ids)
        values = chunk[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: non-finite values.")
        n = len(values)
        if not n:
            continue
        batch_mean = values.mean(axis=0)
        delta = batch_mean - mean
        total = count + n
        m2 += np.square(values - batch_mean).sum(axis=0) + np.square(delta) * count * n / total
        mean += delta * n / total
        count = total
    if not count or (expected_ids is not None and seen != set(expected_ids)):
        raise ValueError(f"{path}: empty or incompatible retained node cohort.")
    return columns, mean, np.sqrt(np.maximum(m2 / count, 0)), count


def write_reductions(algorithm, variant, mean, std):
    combined = pd.concat([mean.add_prefix("mean__"), std.add_prefix("std__")], axis=1)
    for reduction, table in (("mean", mean), ("std", std), ("mean_std", combined)):
        table.index.name = "place"
        atomic_csv(table, graph_feature_path(algorithm, variant, reduction), index=True)


def calculate_variant(variant, places, config=None, algorithm="feather_new", force=False):
    config = config or load_config(CONFIG_PATH)
    paths = [embedding_variant_path(place, variant, algorithm) for place in places]
    columns = variant_columns(config, variant)
    # The large CSVs are not read if the graph feature tables are valid and current.
    for p in paths:
        if list(pd.read_csv(p, nrows=0).columns) != ["node_id", *columns]:
            raise ValueError(f"{p}: incompatible source embedding schema.")
    if not force and graph_cache_valid(config, algorithm, variant, places, paths):
        print(f"[REUSE] {algorithm}/{variant}: graph features", flush=True)
        return
    means, stds = [], []
    for place, path in zip(places, paths):
        ids = read_retained_ids(distance_summary_path(place))
        _, mean, std, count = pool_city(path, columns, ids)
        means.append(mean)
        stds.append(std)
        print(f"[RUN] {algorithm}/{variant}: {place} ({count:,} nodes)", flush=True)
    write_reductions(algorithm, variant, pd.DataFrame(means, index=places, columns=columns),
                     pd.DataFrame(stds, index=places, columns=columns))


def run_pipeline(algorithm="feather_new", force=False):
    config = load_config(CONFIG_PATH)
    places = configured_places(config)
    for name in algorithm_names(algorithm):
        for variant in EMBEDDING_VARIANTS:
            calculate_variant(variant, places, config, name, force)
    print("All requested graph features are ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=[*FEATHER_ALGORITHMS, "both"], default="feather_new")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.algorithm, args.force)
