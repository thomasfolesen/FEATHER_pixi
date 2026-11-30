"""Check the existing HPC inputs before starting the expensive original FEATHER run."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.pipeline_common import (CONFIG_PATH, CACHE_ROOT, FULL_EMBEDDING_VARIANT,
    configured_places, load_config, safe_filename, distance_summary_path,
    embedding_variant_path, variant_columns)


def main():
    config = load_config(CONFIG_PATH)
    places = configured_places(config)
    expected = ["node_id", *variant_columns(config, FULL_EMBEDDING_VARIANT)]
    poi_columns = {"node_id", "feather_exclusion", "average_distance_m",
                   *(f"{c}_mean_distance_m" for c in config["resolved_categories"])}
    errors, cached = [], 0
    for place in places:
        summary = distance_summary_path(place)
        legacy = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, "feather_new")
        original = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, "feather")
        for path, check in ((summary, lambda columns: poi_columns.issubset(columns)),
                            (legacy, lambda columns: columns == expected)):
            try:
                if not check(list(pd.read_csv(path, nrows=0).columns)):
                    errors.append(f"Incompatible CSV header: {path}")
            except (OSError, ValueError) as error:
                errors.append(f"{path}: {error}")
        if original.is_file():
            cached += 1
            try:
                if list(pd.read_csv(original, nrows=0).columns) != expected:
                    errors.append(f"Incompatible original embedding header: {original}")
            except (OSError, ValueError) as error:
                errors.append(f"{original}: {error}")
        else:
            city = CACHE_ROOT / safe_filename(place)
            graph = city / f"city_graph_walking_buffer_{config['CLIP_BUFFER_M']}m_simplified_undirected.pkl"
            boundary = city / "municipality_boundary.geojson"
            for path in (graph, boundary):
                if not path.is_file():
                    errors.append(f"Missing graph/boundary for original FEATHER: {path}")
    if errors:
        raise SystemExit("Preflight failed; no embeddings were generated:\n" + "\n".join(errors))
    print(f"Preflight OK: {len(places)} configured cities; {cached} existing original full embeddings; "
          f"{len(places)-cached} original full embeddings to calculate. Existing FEATHER_new headers checked.", flush=True)
    print("No full FEATHER_new data was read, changed or generated during preflight.", flush=True)


if __name__ == "__main__":
    main()
