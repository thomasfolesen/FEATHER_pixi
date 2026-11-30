"""Create category/evaluation-point mean variants; keep configured r values."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from pipeline.pipeline_common import (CONFIG_PATH, FULL_EMBEDDING_VARIANT, EMBEDDING_VARIANTS,
    FEATHER_ALGORITHMS, algorithm_names, configured_places, embedding_variant_path,
    load_config, variant_columns, distance_summary_path, read_retained_ids)

CHUNK_SIZE = 2000
CATEGORY_MEAN_EVAL_ALL, CATEGORY_ALL_EVAL_MEAN, CATEGORY_MEAN_EVAL_MEAN = EMBEDDING_VARIANTS[1:]


def groups_for(config, variant):
    cats = sorted(config["resolved_categories"])
    points = range(1, config["eval_points"] + 1)
    groups = []
    for r in config["orders"]:
        for component in ("real", "imaginary"):
            def col(category, point):
                return f"r{r}_{category}_eval{point}_{component}"
            if variant == CATEGORY_MEAN_EVAL_ALL:
                groups.extend((f"r{r}_categoryMean_eval{p}_{component}", [col(c, p) for c in cats]) for p in points)
            elif variant == CATEGORY_ALL_EVAL_MEAN:
                groups.extend((f"r{r}_{c}_evalMean_{component}", [col(c, p) for p in points]) for c in cats)
            elif variant == CATEGORY_MEAN_EVAL_MEAN:
                groups.append((f"r{r}_categoryMean_evalMean_{component}", [col(c, p) for c in cats for p in points]))
            else:
                raise ValueError(f"Unknown reduced variant: {variant}")
    return groups


def header_matches(path, columns):
    try:
        return list(pd.read_csv(path, nrows=0).columns) == ["node_id", *columns]
    except (OSError, ValueError, pd.errors.ParserError):
        return False


def create_variants_for_city(place, config, algorithm="feather_new", force=False):
    source = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, algorithm)
    if not header_matches(source, variant_columns(config, FULL_EMBEDDING_VARIANT)):
        raise ValueError(f"Missing or incompatible full embedding: {source}")
    paths = {v: embedding_variant_path(place, v, algorithm) for v in EMBEDDING_VARIANTS[1:]}
    source_mtime = source.stat().st_mtime_ns
    pending = {v: p for v, p in paths.items() if force or not header_matches(p, variant_columns(config, v))
               or p.stat().st_mtime_ns < source_mtime}
    if not pending:
        print(f"[REUSE] {algorithm}: {place} embedding variants", flush=True)
        return
    definitions = {v: groups_for(config, v) for v in pending}
    temps = {v: p.with_name(p.name + ".tmp") for v, p in pending.items()}
    for p in pending.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    expected_ids = set(read_retained_ids(distance_summary_path(place)))
    seen = set()
    print(f"[RUN] {algorithm}: {place}, variants {list(pending)}", flush=True)
    try:
        for n, chunk in enumerate(pd.read_csv(source, dtype={"node_id": str}, chunksize=CHUNK_SIZE)):
            ids = chunk["node_id"]
            if ids.isna().any() or ids.duplicated().any() or seen.intersection(ids):
                raise ValueError(f"{source}: missing or duplicate node IDs.")
            seen.update(ids)
            numeric = chunk.drop(columns="node_id").apply(pd.to_numeric, errors="raise")
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError(f"{source}: non-finite embeddings.")
            for variant, groups in definitions.items():
                data = {"node_id": ids.to_numpy()}
                for output_col, source_cols in groups:
                    data[output_col] = numeric[source_cols].mean(axis=1).to_numpy()
                pd.DataFrame(data).to_csv(temps[variant], mode="w" if n == 0 else "a", header=n == 0, index=False)
        if not seen or seen != expected_ids:
            raise ValueError(f"{source}: embedding IDs do not match retained POI nodes.")
        for v, p in pending.items():
            temps[v].replace(p)
    finally:
        for p in temps.values():
            p.unlink(missing_ok=True)


def run_pipeline(algorithm="feather_new", force=False):
    config = load_config(CONFIG_PATH)
    places = configured_places(config)
    for name in algorithm_names(algorithm):
        for place in places:
            create_variants_for_city(place, config, name, force)
    print("All requested embedding variants are ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=[*FEATHER_ALGORITHMS, "both"], default="feather_new")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.algorithm, args.force)
