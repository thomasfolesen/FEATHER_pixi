"""Calculate shared raw-distance baseline city features and accessibility scores."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.pipeline_common import (CONFIG_PATH, configured_places, load_config, distance_summary_path,
    graph_feature_directory, graph_cache_valid, atomic_csv)
from pipeline.graph_feature_calculation import write_reductions


def calculate_city(place, config):
    path = distance_summary_path(place)
    categories = list(config["resolved_categories"])
    columns = [f"{cat}_mean_distance_m" for cat in categories]
    table = pd.read_csv(path, usecols=["node_id", "feather_exclusion", "average_distance_m", *columns],
                        dtype={"node_id": str})
    if table["node_id"].isna().any() or table["node_id"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate node IDs.")
    excluded = table["feather_exclusion"].fillna("")
    if not excluded.isin(["", "bottom_outlier", "top_outlier", "no_neighbours"]).all():
        raise ValueError(f"{path}: invalid feather_exclusion.")
    retained = table.loc[excluded.eq("")]
    if retained.empty:
        raise ValueError(f"{path}: no retained vertices.")
    raw = retained[columns].apply(pd.to_numeric, errors="raise")
    values = raw.to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"{path}: negative or infinite distances.")
    limit = config["CLIP_BUFFER_M"]
    if limit <= 0:
        raise ValueError("CLIP_BUFFER_M must be positive.")
    filled = raw.clip(upper=limit).fillna(limit).to_numpy(dtype=float)
    score = pd.to_numeric(retained["average_distance_m"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(score).all() or not np.allclose(score, filled.mean(axis=1), rtol=1e-7, atol=1e-6):
        raise ValueError(f"{path}: average_distance_m differs from the configured, filled POI distances.")
    return filled.mean(axis=0), filled.std(axis=0, ddof=0), float(score.mean()), len(retained)


def read_scores(path, places):
    scores = pd.read_csv(path)
    if list(scores.columns) != ["place", "distance_score_m", "vertices"] or scores["place"].duplicated().any():
        raise ValueError(f"{path}: invalid accessibility table.")
    if set(scores["place"]) != set(places):
        raise ValueError(f"{path}: accessibility cohort mismatch.")
    scores = scores.set_index("place").loc[places].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(scores.to_numpy()).all() or (scores["distance_score_m"] < 0).any()
            or (scores["vertices"] <= 0).any() or (scores["vertices"] % 1 != 0).any()):
        raise ValueError(f"{path}: invalid city accessibility scores or counts.")
    return scores


def run_pipeline(force=False):
    config = load_config(CONFIG_PATH)
    places = configured_places(config)
    paths = [distance_summary_path(place) for place in places]
    destination = graph_feature_directory("baseline", "raw_distances") / "city_accessibility.csv"
    if not force and graph_cache_valid(config, "baseline", "raw_distances", places, paths):
        try:
            if destination.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in paths):
                read_scores(destination, places)
                print("[REUSE] baseline graph features and accessibility scores", flush=True)
                return
        except (OSError, ValueError, KeyError):
            pass
    means, stds, scores = [], [], []
    for place in places:
        mean, std, score, count = calculate_city(place, config)
        means.append(mean)
        stds.append(std)
        scores.append({"place": place, "distance_score_m": score, "vertices": count})
        print(f"[RUN] baseline: {place} ({count:,} retained nodes)", flush=True)
    columns = list(config["resolved_categories"])
    write_reductions("baseline", "raw_distances", pd.DataFrame(means, index=places, columns=columns),
                     pd.DataFrame(stds, index=places, columns=columns))
    atomic_csv(pd.DataFrame(scores), destination, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.force)
