# Experiment A only: neighbourhood matching

Copy this directory into the FEATHER_pixi repository root. This version replaces the previous `subgraph_similarity/run_experiment.py` and test. No existing pipeline outputs or Git files are changed by the script. It reads trusted, locally generated graph pickles only.

## Run on ITU HPC

From the repository root:

```bash
sbatch subgraph_similarity/experiment_A.job
```

The job sources `hpc/setup.sh`, requests 4 CPUs, 32 GB RAM, 24 hours in `scavenge`, and writes to `output/subgraph_similarity/experiment_A_h25_JOBID/`. These are initial resource allocations, not measured requirements. The script does not invoke other pipeline stages. The output directory must be new or empty.

Inspect `subgraph_A-JOBID.out` and check `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed`. A successful run writes `COMPLETE.txt`. Archive the output directory from the HPC and download it with `scp` from your local terminal.

## Agreed design

- Copenhagen is the query city; Amsterdam and Surprise, Arizona are searched separately. No combined search.
- Extract 25-hop neighbourhoods on the retained undirected city graph (empty `feather_exclusion`). Parallel streets are one adjacency for hop distance. The extraction is not a metre-radius search.
- Sample up to 500 potential Copenhagen centres in a seeded random order, requiring at least 30 retained vertices and Jaccard overlap <= 0.85 with earlier accepted neighbourhoods. Select five distinct areas jointly nearest the 10th, 30th, 50th, 70th and 90th percentiles of mean clipped POI distance in that sample. Q1 has highest accessibility among the selected areas; Q5 lowest. The same queries are used for both search cities.
- Sample up to 500 candidates in each search city, under the same diversity constraints. The default maximum attempted centres is 5,000 per city. If the requested counts cannot be reached, log and save actual counts; do not silently relax the constraints. Need at least 5 eligible query-pool areas and 2 candidates per search city. Top-k is capped at the actual number of candidates.
- Reuse the full-city embeddings at order 7, with the original 40 evaluation points. Derive the three reduced variants from existing full embeddings at vertex level before pooling; this does not recompute FEATHER. Random walks in the saved embeddings can extend beyond the extracted neighbourhood.
- Use the original distance CSV for baseline; preserve the repository's clipping/missing-value rule (`CLIP_BUFFER_M`), the same retained IDs and population SD. Three pooling approaches: mean, std and mean_std (concatenate). All four variants for each FEATHER algorithm; 27 configurations total.
- Standardise features using candidates in each search city separately for each representation and pool; remove constant dimensions and rank by Euclidean distance. Compare embedding rankings to the baseline using the same pooling approach. Raw numerical distances are not comparable across different representations or search cities. Exact ties are broken by ID for display; ties at top-1/top-k and undefined Spearman values are recorded. Rankings from constant representations are uninformative.
- No Experiment B, shortlist, re-ranking, cluster profiling, spatial-accessibility statistic, degree or edge-length statistics, or paired error analysis. Retain only basic size and accessibility metadata, rankings and qualitative figures.

## Outputs

- `agreement_summary.csv`: per search city, variant, method and pooling, average top-1 agreement, top-k overlap fraction, Spearman correlation, and validity/tie counts across queries.
- `rank_agreement.csv`: individual query agreement metrics.
- `top_matches.csv`: top five candidates per query, method, variant, pool and search city, with POI mean distance differences and size information. `rankings.csv`: all candidate ranks and distances.
- `regions.csv`: centre coordinates and IDs, vertex count, retained city fraction, physical extent, category-wise mean POI distances, overall accessibility, and query percentile targets. `region_memberships.csv`: exact selected query/candidate vertex IDs. `query_selection.csv`: all sampled Copenhagen centres, their scores and selected query labels. `sampling.csv`: requested/accepted sample counts and rejected centres.
- `maps/` and `amenity_comparisons/`: one four-panel map and one amenity bar chart per query and search city (10 of each for default settings). Maps use the same metre and colour scales within a figure and straight adjacency segments, not the exact curved road geometry. Figures default to full category/evaluation variant and mean+SD pooling; all 27 configurations remain in the CSV outputs. Set `--plot-variant` and `--plot-pooling` if a different primary visual configuration is wanted.
- `settings.json`, `config_snapshot.txt`, `COMPLETE.txt`: settings, original config, completion marker. Optional `--save-features` exports pooled vectors; not enabled in the job.

## Inputs and optional checks

Required for each city slug `CITY` (buffer value from input/config.txt):

```
cache/CITY/city_graph_walking_buffer_2000m_simplified_undirected.pkl
output/POI_distances/CITY/CITY_poi_distances.csv
output/FEATHER_embeddings/feather/r_categoryAll_evalAll/CITY/CITY_feather_embeddings.csv
output/FEATHER_embeddings/r_categoryAll_evalAll/CITY/CITY_feather_embeddings.csv
```

Use the existing project environment. On a local machine with Pixi, `pixi run python subgraph_similarity/run_experiment.py --list-cities` checks input existence. `--sample-only` runs the radius/sampling check without reading embeddings, and `--help` lists optional settings. The job already uses the agreed defaults. `pixi run python subgraph_similarity/test_synthetic.py` validates synthetic data without modifying real outputs. Tests include ID alignment, exact pooling, 25-hop selection logic tested on a small graph using radius 3, 5 percentile targets, separate city searches, 27 configurations, rank calculations, map/bar-chart creation, and absence of the removed modes. Real HPC data were not run here.
