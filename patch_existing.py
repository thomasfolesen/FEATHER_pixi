"""Targeted edits to the two existing algorithm/OSM pipeline files.

Keep all unrelated distance, OSM, FEATHER_new and FEATHERG code unchanged.
"""
import ast


def replace_one(source, old, new, path):
    if source.count(old) != 1:
        raise ValueError(f"{path}: expected one matching code block, found {source.count(old)}.\n"
                         f"Expected start: {old[:180]!r}. No files have been changed.")
    return source.replace(old, new, 1)


def patch_feather(source):
    path = "FEATHER/feather.py"
    # Permit the exact correction discussed previously if already made locally.
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FEATHER")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_create_A_tilde")
    call = next(n for n in ast.walk(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "adjacency_matrix")
    if any(k.arg == "weight" and isinstance(k.value, ast.Constant) and k.value.value is None for k in call.keywords):
        return source
    return replace_one(source, "A = nx.adjacency_matrix(graph, nodelist = range(graph.number_of_nodes()))",
                       "A = nx.adjacency_matrix(graph, nodelist=range(graph.number_of_nodes()), weight=None)", path)


def patch_embeddings(source):
    path = "pipeline/FEATHER_embeddings.py"
    if "# Shared FEATHER/FEATHER_new cache upgrade" in source:
        return source
    edits = [
        ("import gc\n", "import argparse\nimport gc\n"),
        ("    FULL_EMBEDDING_VARIANT,\n    embedding_columns,", "    FULL_EMBEDDING_VARIANT,\n    FEATHER_ALGORITHMS,\n    algorithm_names,\n    configured_places,\n    distance_summary_path,\n    read_retained_ids,\n    atomic_csv,\n    embedding_columns,"),
        ("def validate_saved_embedding(embedding_path, node_ids, expected_columns):",
         "def validate_saved_embedding(embedding_path, node_ids, expected_columns, require_order=True):"),
        ("    saved_columns = list(header.columns[1:])\n    if saved_columns != list(expected_columns):",
         "    saved_columns = list(header.columns[1:])\n    if index_column != 'node_id' or saved_columns != list(expected_columns):"),
        ("    if saved_ids.duplicated().any():", "    if saved_ids.isna().any() or saved_ids.duplicated().any():"),
        ("    if saved_ids.tolist() != expected_ids:",
         "    matches = (saved_ids.tolist() == expected_ids if require_order\n               else set(saved_ids) == set(expected_ids))\n    if not matches:"),
        ("def process_city(place, config):", "# Shared FEATHER/FEATHER_new cache upgrade\ndef process_city(place, config, algorithm='feather_new', reuse_distances_only=False, validate_only=False):"),
        ("    embedding_path = embedding_variant_path(\n        place,\n        FULL_EMBEDDING_VARIANT,\n    )\n    embedding_folder = embedding_path.parent",
         """    embedding_path = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, algorithm)
    embedding_folder = embedding_path.parent
    had_summary = summary_path.is_file()

    # Existing full embeddings can be validated without rebuilding/projecting the graph.
    if embedding_path.is_file() and had_summary:
        expected_columns = embedding_columns(categories, orders, eval_points)
        validate_saved_embedding(embedding_path, read_retained_ids(summary_path),
                                 expected_columns, require_order=False)
        print(f"[REUSE] {algorithm}: {place}", flush=True)
        return
    if validate_only:
        raise FileNotFoundError(f"Missing cached full embedding or POI distances: {embedding_path}; {summary_path}")
    if reuse_distances_only and not had_summary:
        raise FileNotFoundError(f"Missing POI CSV (reuse-only job): {summary_path}")"""),
        ("    if summary_path.is_file():\n        distance_summary, distances = load_distance_summary(",
         "    if had_summary:\n        distance_summary, distances = load_distance_summary("),
        ("""    distance_summary["feather_exclusion"] = excluded

    summary_folder.mkdir(parents=True, exist_ok=True)
    distance_summary.to_csv(summary_path, index=True)
    print(f"Saved distance CSV: {summary_path}", flush=True)""",
         """    previous = distance_summary.get("feather_exclusion")
    same_exclusion = previous is not None and previous.fillna("").astype(str).equals(excluded.astype(str))
    # The original FEATHER must use exactly the same retained nodes as the saved FEATHER_new.
    # Never overwrite shared distance/exclusion data in the reuse-only HPC job.
    if had_summary and not same_exclusion:
        legacy = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, "feather_new")
        original = embedding_variant_path(place, FULL_EMBEDDING_VARIANT, "feather")
        if reuse_distances_only or legacy.is_file() or original.is_file():
            raise ValueError(f"{summary_path}: saved feather_exclusion differs from the current filtered graph. "
                             "Stop and investigate rather than modifying shared inputs.")
    if not had_summary or not same_exclusion:
        distance_summary["feather_exclusion"] = excluded
        atomic_csv(distance_summary, summary_path, index=True)
        print(f"Saved distance CSV: {summary_path}", flush=True)
    else:
        print(f"[REUSE] POI distance CSV and exclusions: {summary_path}", flush=True)"""),
        ("    # FEATHER_new calculates every order through max_order.", "    # Both FEATHER algorithms calculate every order through max_order."),
        ("            f\"Calculating FEATHER embeddings through r = {max_order}; \"", "            f\"Calculating {algorithm} embeddings through r = {max_order}; \""),
        ("        from FEATHER.feather import FEATHER_new\n\n        model = FEATHER_new(",
         "        from FEATHER.feather import FEATHER, FEATHER_new\n\n        model_class = FEATHER if algorithm == 'feather' else FEATHER_new\n        model = model_class("),
        ("        table.to_csv(embedding_path, index=True)", "        atomic_csv(table, embedding_path, index=True)"),
        ("def run_pipeline():\n    global CLIP_BUFFER_M, NEAREST_POIS",
         "def run_pipeline(algorithm='feather_new', reuse_distances_only=False, validate_only=False):\n    global CLIP_BUFFER_M, NEAREST_POIS"),
        ("    for place in config[\"places\"]:\n        process_city(place, config)\n        gc.collect()",
         "    for name in algorithm_names(algorithm):\n        for place in configured_places(config):\n            process_city(place, config, name, reuse_distances_only, validate_only)\n            gc.collect()"),
        ("if __name__ == \"__main__\":\n    run_pipeline()",
         """if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=[*FEATHER_ALGORITHMS, "both"], default="feather_new")
    parser.add_argument("--reuse-distances-only", action="store_true", help="Fail instead of calculating any missing POI distances.")
    parser.add_argument("--validate-only", action="store_true", help="Read existing full CSV headers and node IDs; never generate or overwrite files.")
    args = parser.parse_args()
    run_pipeline(args.algorithm, args.reuse_distances_only, args.validate_only)"""),
    ]
    for old, new in edits:
        source = replace_one(source, old, new, path)
    return source
