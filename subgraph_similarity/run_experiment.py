#!/usr/bin/env python3
"""Simplified Experiment A: independent urban-neighbourhood matching.

Three Copenhagen queries (original Q1, Q3, Q5); mean pooling of the full
existing FEATHER representations; unstandardised MAE; one match per method.
POI variability and street-network statistics are descriptive only, calculated
for the selected neighbourhoods. No new embeddings or downloads are required.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parent.parent
VARIANT = 'r_categoryAll_evalAll'
METHODS = ('baseline', 'feather', 'feather_new')
BASE = 'raw_distances'
QUERY_LABELS = ('Q1', 'Q3', 'Q5')



def log(message):
    print(message, flush=True)


def slug(name):
    return re.sub(r'[^a-zA-Z]+', '_', name).strip('_').lower()


def config_load(root):
    # Use the repository's own parser and category ordering, not a second schema.
    sys.path.insert(0, str(root))
    from pipeline.pipeline_common import load_config
    return load_config(root / 'input' / 'config.txt')


def places(config):
    result = {slug(p): p for p in config['places']}
    if len(result) != len(config['places']):
        raise ValueError('Duplicate normalized city names in config.')
    return result


def paths(root, city, config):
    clip = config['CLIP_BUFFER_M']
    out = root / 'output'
    embed = out / 'FEATHER_embeddings'
    return {
        'poi': out / 'POI_distances' / city / f'{city}_poi_distances.csv',
        'graph': root / 'cache' / city / f'city_graph_walking_buffer_{clip}m_simplified_undirected.pkl',
        'feather': embed / 'feather' / VARIANT / city / f'{city}_feather_embeddings.csv',
        'feather_new': embed / VARIANT / city / f'{city}_feather_embeddings.csv',
    }


def need_files(ps, keys):
    missing = [str(ps[k]) for k in keys if not ps[k].is_file()]
    if missing:
        raise FileNotFoundError('Missing saved input(s); no downloads or recalculation are performed:\n  ' + '\n  '.join(missing))


@dataclass
class City:
    name: str
    key: str
    ids: list
    graph: nx.Graph
    coords: np.ndarray
    lonlat: np.ndarray
    raw: np.ndarray
    categories: list
    clip: float
    # Unique undirected adjacency, used for hop extraction and maps.
    su: np.ndarray
    sv: np.ndarray


def local_coords(graph, ids):
    coords = np.array([(graph.nodes[n]['x'], graph.nodes[n]['y']) for n in ids], dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite coordinates in cached graph.')
    if not graph.graph.get('crs'):
        raise ValueError('Cached graph has no CRS.')
    crs = CRS.from_user_input(graph.graph['crs'])
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    lon, lat = to_ll.transform(coords[:, 0], coords[:, 1])
    lon0, lat0 = float(np.median(lon)), float(np.median(lat))
    aeqd = CRS.from_proj4(f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs')
    x, y = Transformer.from_crs(crs, aeqd, always_xy=True).transform(coords[:, 0], coords[:, 1])
    result = np.column_stack([x, y])
    if not np.isfinite(result).all():
        raise ValueError('Projection produced nonfinite coordinates.')
    return result, np.column_stack([lon,lat])


def load_city(root, key, config):
    ps = paths(root, key, config)
    need_files(ps, ('poi', 'graph'))
    cats = list(config['resolved_categories'])
    clip = float(config['CLIP_BUFFER_M'])
    cols = [f'{c}_mean_distance_m' for c in cats]
    table = pd.read_csv(ps['poi'], usecols=['node_id','feather_exclusion','average_distance_m',*cols], dtype={'node_id': str})
    if table.node_id.isna().any() or table.node_id.duplicated().any():
        raise ValueError(f'{ps["poi"]}: duplicate or missing node IDs.')
    excl = table.feather_exclusion.fillna('')
    if not excl.isin(['','bottom_outlier','top_outlier','no_neighbours']).all():
        raise ValueError(f'{ps["poi"]}: unexpected feather_exclusion value.')
    retained = table.loc[excl.eq('')].set_index('node_id').sort_index()
    if retained.empty:
        raise ValueError(f'{key}: no retained vertices.')
    arr = retained[cols].apply(pd.to_numeric, errors='raise').to_numpy(float)
    if np.isinf(arr).any() or (arr < 0).any():
        raise ValueError(f'{key}: negative/infinite POI distance.')
    raw = np.where(np.isnan(arr), clip, np.minimum(arr, clip))
    scores = pd.to_numeric(retained.average_distance_m, errors='raise').to_numpy(float)
    if not np.isfinite(scores).all() or not np.allclose(raw.mean(axis=1), scores, rtol=1e-7, atol=1e-6):
        raise ValueError(f'{key}: average_distance_m inconsistent with clipping in config.')
    # Only unpickle trusted files created by your own pipeline.
    with ps['graph'].open('rb') as f:
        original = pickle.load(f)
    if not isinstance(original, nx.Graph) or original.is_directed():
        raise ValueError(f'{key}: expected undirected NetworkX graph cache.')
    lookup = {str(n): n for n in original.nodes}
    if len(lookup) != original.number_of_nodes():
        raise ValueError(f'{key}: graph IDs collide as strings.')
    ids = retained.index.tolist()
    absent = set(ids) - lookup.keys()
    if absent:
        raise ValueError(f'{key}: {len(absent)} retained IDs absent from graph cache.')
    all_absent = set(table.node_id) - lookup.keys()
    if all_absent:
        raise ValueError(f'{key}: {len(all_absent)} municipality distance IDs absent from graph cache.')
    native = [lookup[n] for n in ids]
    coords, lonlat = local_coords(original, native)
    # Use exactly the retained vertex cohort, as in the embedding pipeline.
    index = {n: i for i, n in enumerate(native)}
    g = nx.Graph()
    g.add_nodes_from(range(len(ids)))
    g.add_edges_from((index[u], index[v]) for u, v in original.subgraph(native).edges() if u != v)
    if g.number_of_edges() == 0 or any(d == 0 for _, d in g.degree()):
        raise ValueError(f'{key}: retained graph has no edges or unexpected isolated vertices.')
    edges = np.asarray(list(g.edges), dtype=np.int64)
    city = City(places(config)[key], key, ids, g, coords, lonlat, raw,
                cats, clip, edges[:, 0], edges[:, 1])
    log(f'Loaded {key}: {len(ids):,} retained vertices, {g.number_of_edges():,} unique adjacencies.')
    return city


@dataclass
class Region:
    id: str
    city: str
    center: int | None
    nodes: np.ndarray
    role: str
    metrics: dict | None = None
    query_label: str = ""
    target_percentile: float | None = None
    target_score_m: float | None = None


def sample_regions(city, role, count, radius, rng, min_nodes, max_overlap, max_city_fraction,
                   centers=None, max_attempts=0):
    # BFS in the same retained, undirected graph used for embedding calculation.
    # No spatial radius or weighted shortest path is substituted for hops.
    id_to_index = {n:i for i,n in enumerate(city.ids)}
    explicit = centers is not None and len(centers) > 0
    if explicit:
        unknown = set(centers) - id_to_index.keys()
        if unknown: raise ValueError(f'{city.key}: centre IDs not retained: {sorted(unknown)}')
        if len(set(centers)) != len(centers): raise ValueError('Duplicate explicit centre IDs.')
        order = [id_to_index[n] for n in centers]
        count = len(order)
    else:
        order = rng.permutation(len(city.ids))
    accepted, sets = [], []
    rejected = {'too_small':0, 'too_large':0, 'overlap':0}
    attempts = 0
    limit = len(order) if explicit or max_attempts == 0 else min(len(order),max_attempts)
    for centre in order[:limit]:
        centre = int(centre)
        attempts += 1
        reached = set(nx.single_source_shortest_path_length(city.graph,centre,cutoff=radius))
        size = len(reached)
        reason = None
        if size < min_nodes: reason = 'too_small'
        elif size / len(city.ids) > max_city_fraction: reason = 'too_large'
        else:
            for previous in sets:
                # If sizes are very different, Jaccard cannot exceed the limit.
                if min(size,len(previous))/max(size,len(previous)) <= max_overlap: continue
                both = len(reached.intersection(previous))
                if both/(size+len(previous)-both) > max_overlap:
                    reason = 'overlap'; break
        if reason:
            rejected[reason] += 1
            if explicit:
                raise ValueError(f'Explicit centre {city.ids[centre]} rejected: {reason}. Adjust sampling flags if intentional.')
            continue
        ident = f'{city.key}__{role}__{city.ids[centre]}'
        accepted.append(Region(ident,city.key,centre,np.asarray(sorted(reached),dtype=np.int64),role))
        sets.append(reached)
        if len(accepted) >= count: break
    log(f'{city.key} {role}: accepted {len(accepted)}/{count}; attempts={attempts}; rejections={rejected}')
    if len(accepted)<count:
        log('WARNING: requested count not reached; actual count is recorded, no sampling limits relaxed.')
    if not accepted: raise ValueError(f'{city.key}: no eligible {role} regions. Try smaller radius/min-nodes or change overlap/fraction limit.')
    return accepted, dict(city=city.key,role=role,requested=count,accepted=len(accepted),attempts=attempts,**rejected)


def members_matrix(regions, n):
    # Sparse row-normalised membership matrix, one row per neighbourhood.
    counts = np.asarray([len(r.nodes) for r in regions], dtype=np.int64)
    indptr = np.r_[0,np.cumsum(counts)]
    indices = np.concatenate([r.nodes for r in regions])
    data = np.repeat(1.0/counts, counts)
    return sparse.csr_matrix((data,indices,indptr),shape=(len(regions),n))


def feature_names(cats, points, order):
    return [f'r{order}_{c}_eval{p}_{part}'
            for part in ('real', 'imaginary') for c in cats
            for p in range(1, points + 1)]


def stream_embeddings(path, city, W, config, order, chunk_size):
    """Mean-pool existing full-variant embeddings without loading the entire CSV."""
    expected = feature_names(city.categories, config['eval_points'], order)
    header = list(pd.read_csv(path, nrows=0).columns)
    actual = [c for c in header if c.startswith(f'r{order}_')]
    if not header or header[0] != 'node_id' or set(expected) != set(actual) or len(actual) != len(expected):
        raise ValueError(f'{path}: r={order} columns disagree with category/evaluation config.')
    pooled = np.zeros((W.shape[0], len(expected)))
    idmap = {node: i for i, node in enumerate(city.ids)}
    seen = np.zeros(len(city.ids), dtype=bool)
    Wc = W.tocsc()
    for chunk in pd.read_csv(path, usecols=['node_id', *expected], dtype={'node_id': str}, chunksize=chunk_size):
        ids = chunk.node_id
        pos = ids.map(idmap)
        if ids.isna().any() or ids.duplicated().any() or pos.isna().any():
            raise ValueError(f'{path}: duplicate/missing/unexpected node ID.')
        pos = pos.to_numpy(dtype=np.int64)
        if seen[pos].any():
            raise ValueError(f'{path}: repeated node ID across chunks.')
        seen[pos] = True
        vals = chunk[expected].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f'{path}: nonfinite embedding.')
        sub = Wc[:, pos].tocsr()
        if sub.nnz:
            used = np.asarray(sub.getnnz(axis=0)).ravel() > 0
            pooled += sub[:, used] @ vals[used]
    if not seen.all():
        raise ValueError(f'{path}: {int((~seen).sum())} retained node IDs missing.')
    log(f'Mean-pooled {path} from {int(seen.sum()):,} nodes.')
    return pooled


def pool_city_regions(root, city, regions, config, order, chunk_size):
    W = members_matrix(regions, len(city.ids))
    result = {'baseline': W @ city.raw}
    ps = paths(root, city.key, config)
    need_files(ps, METHODS[1:])
    for method in METHODS[1:]:
        result[method] = stream_embeddings(ps[method], city, W, config, order, chunk_size)
    return result


def distances(q, c):
    """Unstandardised mean absolute difference, including every feature."""
    from scipy.spatial.distance import cdist
    q, c = np.asarray(q, dtype=float), np.asarray(c, dtype=float)
    if q.ndim != 2 or c.ndim != 2 or q.shape[1] != c.shape[1] or q.shape[1] == 0:
        raise ValueError('Query and candidate vectors must have matching, nonempty feature dimensions.')
    if not len(q) or not len(c) or not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('Query and candidate feature matrices must be nonempty and finite.')
    return cdist(q, c, metric='cityblock') / q.shape[1]


def write_feature_tables(out, regions, features, cats, points, order):
    for method, data in features.items():
        variant = BASE if method == 'baseline' else VARIANT
        names = cats if method == 'baseline' else feature_names(cats, points, order)
        folder = out / 'features' / method / variant
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data, index=pd.Index([r.id for r in regions], name='region_id'),
                     columns=names).to_csv(folder / 'mean.csv')

def safe_out(root, out, default):
    out=(root/default if out is None else Path(out).expanduser().resolve())
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Choose a new --output directory to avoid mixing runs.')
    out.mkdir(parents=True,exist_ok=True)
    return out


def save_json(path, data):
    path.write_text(json.dumps(data,indent=2,default=str)+'\n',encoding='utf-8')



def describe_region(city, region):
    """Identification/mean accessibility metadata, not size-based evaluation."""
    mean = city.raw[region.nodes].mean(axis=0)
    region.metrics = {
        'vertices': len(region.nodes),  # membership audit only
        'accessibility_mean_m': float(mean.mean()),
        **{f'poi_mean__{c}': float(mean[i]) for i, c in enumerate(city.categories)},
    }
    return region.metrics

def select_queries(city, pool, count):
    """Nearest distinct sampled regions to percentile targets, ordered by score."""
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} eligible query-pool neighbourhoods for {count} queries.')
    scores = np.array([city.raw[r.nodes].mean() for r in pool])
    percentiles = (np.arange(count) + .5) / count * 100
    targets = np.percentile(scores, percentiles)
    # Match ordered targets to ordered regions, without choosing one region twice.
    # Dynamic programming minimises total absolute deviation from percentile targets.
    order = np.lexsort((np.array([r.id for r in pool]), scores))
    cost = np.full((count + 1, len(pool) + 1), np.inf)
    take = np.zeros_like(cost, dtype=bool)
    cost[0, :] = 0
    for i in range(1, count + 1):
        for j in range(1, len(pool) + 1):
            skip = cost[i, j-1]
            use = cost[i-1, j-1] + abs(scores[order[j-1]] - targets[i-1])
            if use < skip:
                cost[i, j] = use
                take[i, j] = True
            else:
                cost[i, j] = skip
    selected = []
    i, j = count, len(pool)
    while i:
        if j == 0:
            raise RuntimeError('Could not select distinct query neighbourhoods.')
        if take[i, j]:
            selected.append(pool[order[j-1]])
            i -= 1
        j -= 1
    selected.reverse()
    for i, r in enumerate(selected):
        r.role = 'query'
        r.id = f'{city.key}__query__{city.ids[r.center]}'
        r.query_label = f'Q{i+1}'
        r.target_percentile = float(percentiles[i])
        r.target_score_m = float(targets[i])
    # Preserve the exact old Q1/Q3/Q5 selections by first selecting all five.
    for r in selected:
        if r.query_label not in QUERY_LABELS:
            r.query_label = ''
    selected = [r for r in selected if r.query_label in QUERY_LABELS]
    log('Selected queries: ' + ', '.join(f'{r.query_label}: {city.raw[r.nodes].mean():.1f} m (p{r.target_percentile:g})' for r in selected))
    return selected, pd.DataFrame({'center_node_id': [city.ids[r.center] for r in pool],
                                   'accessibility_mean_m': scores,
                                   'vertices': [len(r.nodes) for r in pool],
                                   'selected_query': [r.query_label for r in pool],
                                   'target_percentile': [r.target_percentile if r.query_label else None for r in pool]})


def do_matching(query, candidates, qf, cf):
    """Independently rank the same candidates for each of the three methods."""
    cid = np.asarray([r.id for r in candidates])
    rank_rows, match_rows = [], []
    for method in METHODS:
        matrix = distances(qf[method], cf[method])
        for qi, q in enumerate(query):
            d = matrix[qi]
            # Exact MAE then candidate ID for deterministic ties.
            ordered = np.lexsort((cid, d))
            tie = len(ordered) > 1 and d[ordered[0]] == d[ordered[1]]
            info = dict(query_id=q.id, query_label=q.query_label, query_city=q.city,
                        search_city=candidates[0].city, method=method,
                        variant=BASE if method == 'baseline' else VARIANT, pooling='mean',
                        candidate_count=len(cid), feature_dimensions=qf[method].shape[1],
                        distance_unit='m' if method == 'baseline' else 'dimensionless')
            for rank, ci in enumerate(ordered, 1):
                row = dict(**info, rank=rank, candidate_id=str(cid[ci]), distance=float(d[ci]))
                rank_rows.append(row)
                if rank == 1:
                    match_rows.append(dict(**row, tied_best=bool(tie)))
    return rank_rows, match_rows


def selected_statistics(root, config, cities, regions, matches):
    """Describe unique selected regions only, using cached physical edge lengths.

    Degree counts distinct retained neighbours in the full retained city graph.
    Edge lengths use original undirected cached edges with both endpoints in the
    region; parallel edges are counted separately, self-loops excluded.
    All SDs use the population definition (ddof=0).
    """
    selected_ids = set(matches.query_id) | set(matches.candidate_id)
    records = []
    for key, city in cities.items():
        chosen = [r for r in regions[key] if r.id in selected_ids]
        if not chosen:
            continue
        ps = paths(root, key, config)
        with ps['graph'].open('rb') as f:
            original = pickle.load(f)
        lookup = {str(n): n for n in original.nodes}
        for r in chosen:
            raw = city.raw[r.nodes]
            means = raw.mean(axis=0)
            sds = raw.std(axis=0, ddof=0)
            native = [lookup[city.ids[i]] for i in r.nodes]
            lengths = []
            for u, v, data in original.subgraph(native).edges(data=True):
                if u == v:
                    continue
                try:
                    length = float(data['length'])
                except (KeyError, TypeError, ValueError) as e:
                    raise ValueError(f'{key}: missing/invalid stored edge length for ({u}, {v}).') from e
                if not np.isfinite(length) or length < 0:
                    raise ValueError(f'{key}: nonfinite/negative stored edge length for ({u}, {v}).')
                lengths.append(length)
            if not lengths:
                raise ValueError(f'{r.id}: no internal edges with stored lengths.')
            degrees = [city.graph.degree(int(i)) for i in r.nodes]
            records.append(dict(region_id=r.id, city=key, role=r.role,
                                query_label=r.query_label, center_node_id=city.ids[r.center],
                                accessibility_mean_m=float(means.mean()),
                                mean_poi_category_sd_m=float(sds.mean()),
                                mean_degree=float(np.mean(degrees)),
                                mean_edge_length_m=float(np.mean(lengths)),
                                sd_edge_length_m=float(np.std(lengths, ddof=0)),
                                **{f'poi_mean__{c}': float(means[i]) for i, c in enumerate(city.categories)},
                                **{f'poi_sd__{c}': float(sds[i]) for i, c in enumerate(city.categories)}))
        del original
        log(f'{key}: calculated descriptive statistics for {len(chosen)} selected regions.')
    stats = pd.DataFrame(records)
    if set(stats.region_id) != selected_ids or stats.region_id.duplicated().any():
        raise RuntimeError('Selected-statistics IDs do not match selected neighbourhoods.')
    return stats


def add_match_differences(matches, stats, cats):
    """Compare each selected match with its query on common descriptive measures."""
    by_id = stats.set_index('region_id', verify_integrity=True)
    rows = []
    for row in matches.to_dict('records'):
        q, m = by_id.loc[row['query_id']], by_id.loc[row['candidate_id']]
        mean_cols = [f'poi_mean__{c}' for c in cats]
        sd_cols = [f'poi_sd__{c}' for c in cats]
        rows.append(dict(**row,
                         query_accessibility_m=q.accessibility_mean_m,
                         match_accessibility_m=m.accessibility_mean_m,
                         poi_mean_mae_m=float(np.mean(np.abs(q[mean_cols].to_numpy(float)-m[mean_cols].to_numpy(float)))),
                         poi_sd_mae_m=float(np.mean(np.abs(q[sd_cols].to_numpy(float)-m[sd_cols].to_numpy(float)))),
                         mean_degree_abs_diff=abs(q.mean_degree-m.mean_degree),
                         mean_edge_length_abs_diff_m=abs(q.mean_edge_length_m-m.mean_edge_length_m),
                         sd_edge_length_abs_diff_m=abs(q.sd_edge_length_m-m.sd_edge_length_m)))
    return pd.DataFrame(rows)

SHORT = {'copenhagen_municipality_denmark': 'Copenhagen',
         'amsterdam_north_holland_netherlands': 'Amsterdam',
         'surprise_arizona_usa': 'Surprise, AZ'}
LABELS = ['Query', 'Baseline', 'FEATHER', 'FEATHER_new']
METHOD_COLORS = ['#64748b', '#d97706', '#2563eb', '#059669']
ACCENT = '#1768ac'


def short_city_name(city, config):
    return SHORT.get(city, places(config)[city].split(',')[0])


def load_map_city(root, key, config):
    ps = paths(root, key, config)
    cats = list(config['resolved_categories'])
    cols = [f'{c}_mean_distance_m' for c in cats]
    clip = config['CLIP_BUFFER_M']
    table = pd.read_csv(ps['poi'], usecols=['node_id','feather_exclusion','average_distance_m',*cols],
                        dtype={'node_id': str})
    if table.node_id.isna().any() or table.node_id.duplicated().any():
        raise ValueError(f'{key}: missing/duplicate POI IDs')
    table = table.set_index('node_id').sort_index()
    excl = table.feather_exclusion.fillna('')
    if not excl.isin(['','bottom_outlier','top_outlier','no_neighbours']).all():
        raise ValueError(f'{key}: unexpected exclusion values')
    retained = excl.eq('').to_numpy()
    values = table[cols].apply(pd.to_numeric, errors='raise').to_numpy(float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f'{key}: negative/infinite POI distances')
    score = np.where(np.isnan(values), clip, np.minimum(values, clip)).mean(axis=1)
    if not np.allclose(score, table.average_distance_m.to_numpy(float), rtol=1e-7, atol=1e-6):
        raise ValueError(f'{key}: distance scores do not match the saved config')
    # Only use trusted graph pickles created by the thesis pipeline.
    with ps['graph'].open('rb') as f:
        graph = pickle.load(f)
    if not isinstance(graph, nx.Graph) or graph.is_directed():
        raise ValueError(f'{key}: expected undirected graph')
    lookup = {str(n): n for n in graph.nodes}
    if len(lookup) != len(graph) or not set(table.index).issubset(lookup):
        raise ValueError(f'{key}: saved POI IDs do not agree with the cached graph')
    native = [lookup[i] for i in table.index]
    coords, _ = local_coords(graph, native)
    index = {n: i for i, n in enumerate(native)}
    # All municipal vertices, including FEATHER exclusions; omit the download buffer.
    # Draw unique straight adjacency segments as in the original figures.
    edges = np.array([(index[u], index[v]) for u,v in nx.Graph(graph.subgraph(native)).edges()
                      if u != v], dtype=np.int64).reshape(-1,2)
    print(f'{key}: {len(table):,} municipality nodes; {retained.sum():,} retained', flush=True)
    return dict(coords=coords, ids={n:i for i,n in enumerate(table.index)}, retained=retained,
                score=score, edges=edges)


def bounds(points):
    return points.min(axis=0), points.max(axis=0)


def dimensions(points, pad=.06):
    lo, hi = bounds(points)
    return np.maximum(hi-lo, 1.) * (1+2*pad)


def frame(ax, points, size=None):
    lo, hi = bounds(points)
    mid = (lo+hi)/2
    span = dimensions(points) if size is None else np.asarray(size)
    ax.set(xlim=(mid[0]-span[0]/2,mid[0]+span[0]/2),
           ylim=(mid[1]-span[1]/2,mid[1]+span[1]/2), aspect='equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)


def scalebar(ax):
    # A nice round metre scale, positioned in axes' bottom-left corner in data coordinates.
    x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim()
    width=x1-x0; height=y1-y0
    target=width*.19
    decade=10.**np.floor(np.log10(target))
    length=max(v*decade for v in (.1,.2,.5,1,2,5,10) if v*decade<=target)
    x=x0+.04*width; y=y0+.045*height
    ax.plot([x,x+length],[y,y],color='#222222',lw=2,zorder=8,solid_capstyle='butt')
    label=f'{length/1000:g} km' if length>=1000 else f'{length:g} m'
    ax.text(x+length/2,y+.015*height,label,ha='center',va='bottom',fontsize=8,zorder=9,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))


def selection(row, member_ids, city):
    try:
        idx=np.array([city['ids'][n] for n in member_ids],dtype=int)
        center=city['ids'][row.center_node_id]
    except KeyError as e:
        raise ValueError(f'{row.name}: node missing from saved municipality graph: {e}') from e
    if len(idx)!=int(row.vertices) or len(np.unique(idx))!=len(idx) or center not in idx:
        raise ValueError(f'{row.name}: membership count/centre mismatch')
    if not city['retained'][idx].all():
        raise ValueError(f'{row.name}: saved selected nodes are no longer retained')
    if not np.isclose(city['score'][idx].mean(),float(row.accessibility_mean_m),rtol=1e-7,atol=1e-6):
        raise ValueError(f'{row.name}: accessibility score differs from saved result')
    mask=np.zeros(len(city['coords']),bool); mask[idx]=True
    edges=city['edges']; selected_edges=edges[mask[edges].all(axis=1)]
    return dict(row=row, city=city, idx=idx, center=center,
                points=city['coords'][idx], lines=city['coords'][selected_edges])


def draw_zoom(selected, config, title, path, mode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    common=np.max([dimensions(s['points']) for s in selected],axis=0)
    aspect=common[0]/common[1]
    fig=plt.figure(figsize=(np.clip(7.4*aspect+1.3,7.5,12),8.5),layout='constrained')
    gs=fig.add_gridspec(2,3,width_ratios=[1,1,.045])
    axes=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]
    cax=fig.add_subplot(gs[:,2])
    norm=Normalize(0,config['CLIP_BUFFER_M'])
    for ax,s,label in zip(axes,selected,LABELS):
        city=s['city']; row=s['row']; points=s['points']
        ax.add_collection(LineCollection(s['lines'],colors='#8c969d',linewidths=.55,alpha=.75,zorder=1))
        sc=ax.scatter(points[:,0],points[:,1],c=city['score'][s['idx']],s=6,
                      cmap='viridis_r',norm=norm,linewidths=0,zorder=2,rasterized=True)
        ax.scatter(*city['coords'][s['center']],marker='*',s=82,facecolors='white',
                   edgecolors='#222222',linewidths=1,zorder=5)
        frame(ax,points,common if mode=='shared' else None); scalebar(ax)
        ax.set_title(f'{label} - {short_city_name(row.city,config)}\nMean POI distance: {row.accessibility_mean_m:.0f} m',fontsize=10)
    fig.colorbar(sc,cax=cax,label='Mean clipped POI distance (m)')
    fig.suptitle(title+'\n'+('Shared physical scale; bounding-box centred' if mode=='shared' else 'Individual zoom; compare using scale bars'),fontsize=12)
    fig.savefig(path,dpi=240,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def draw_context(selected,config,title,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig,axes=plt.subplots(2,2,figsize=(10,8.5),layout='constrained')
    for ax,s,label in zip(axes.flat,selected,LABELS):
        city=s['city']; row=s['row']; points=city['coords']
        ax.add_collection(LineCollection(points[city['edges']],colors='#bfc3c7',linewidths=.23,alpha=.8,zorder=1))
        ax.add_collection(LineCollection(s['lines'],colors=ACCENT,linewidths=.85,alpha=.9,zorder=3))
        ax.scatter(s['points'][:,0],s['points'][:,1],s=2,c=ACCENT,linewidths=0,zorder=4,rasterized=True)
        ax.scatter(*points[s['center']],marker='*',s=72,facecolors='white',edgecolors='#222222',linewidths=1,zorder=5)
        frame(ax,points); scalebar(ax)
        ax.set_title(f'{label} - {short_city_name(row.city,config)}',fontsize=10)
    # Figure-level title describes the legend; keep axes uncluttered.
    fig.suptitle(title+'\nGrey: city graph | Blue: selected subgraph | Star: centre vertex',fontsize=11)
    fig.savefig(path,dpi=240,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)



def draw_amenities(selected, config, title, path, statistic='mean'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cats = list(config['resolved_categories'])
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    x = np.arange(len(cats)); width = .2
    for i, (s, label) in enumerate(zip(selected, LABELS)):
        row = s['stats']
        ax.bar(x+(i-1.5)*width, [row[f'poi_{statistic}__{c}'] for c in cats], width, label=label, color=METHOD_COLORS[i])
    ylabel = 'Mean clipped POI distance (m)' if statistic == 'mean' else 'SD of clipped POI distances (m)'
    ax.set(xticks=x, xticklabels=[c.replace('_', ' ') for c in cats], ylabel=ylabel,
           title=title, ylim=(0, config['CLIP_BUFFER_M']*1.03 if statistic == 'mean' else config['CLIP_BUFFER_M']*.515))
    ax.tick_params(axis='x', labelrotation=35)
    for lab in ax.get_xticklabels(): lab.set_ha('right')
    ax.legend(ncol=2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_street_network(selected, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), layout='constrained')
    metrics = [('mean_degree', 'Mean vertex degree', 'Neighbours'),
               ('mean_edge_length_m', 'Mean edge length', 'Metres'),
               ('sd_edge_length_m', 'SD of edge lengths', 'Metres')]
    for ax, (key, name, unit) in zip(axes, metrics):
        ax.bar(range(4), [s['stats'][key] for s in selected], color=METHOD_COLORS)
        ax.set(xticks=range(4), xticklabels=LABELS, title=name, ylabel=unit, ylim=(0, None))
        ax.tick_params(axis='x', labelrotation=30)
        for lab in ax.get_xticklabels(): lab.set_ha('right')
    fig.suptitle(title)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_saved_matches(root, result, config, settings, out, zoom_scale):
    """Use saved membership and statistics; do not read embedding CSVs."""
    region = pd.read_csv(result/'regions.csv', dtype={'region_id': str, 'center_node_id': str}).set_index('region_id', verify_integrity=True)
    matches = pd.read_csv(result/'top_matches.csv', dtype={'query_id': str, 'candidate_id': str})
    stats = pd.read_csv(result/'neighbourhood_statistics.csv', dtype={'region_id': str, 'center_node_id': str}).set_index('region_id', verify_integrity=True)
    groups = []
    for q in region[region.role=='query'].sort_values('query_label').itertuples():
        for search in settings['search_cities']:
            sub = matches[(matches.query_id==q.Index)&(matches.search_city==search)]
            if len(sub)!=3 or set(sub.method)!=set(METHODS) or not sub['rank'].eq(1).all():
                raise ValueError(f'Missing/duplicate rank-one matches: {q.Index}, {search}')
            ids = [q.Index] + [sub.loc[sub.method==m,'candidate_id'].iloc[0] for m in METHODS]
            if any(region.loc[i,'city']!=search or region.loc[i,'role']!='candidate' for i in ids[1:]):
                raise ValueError('Candidate city/role mismatch')
            groups.append((q.query_label,search,ids))
    if not groups: raise ValueError('No saved query/match groups')
    required = {i for _,_,ids in groups for i in ids}
    memberships = {i: [] for i in required}
    for chunk in pd.read_csv(result/'region_memberships.csv', dtype={'region_id':str,'node_id':str}, chunksize=250000):
        for rid,g in chunk[chunk.region_id.isin(required)].groupby('region_id',sort=False):
            memberships[rid].extend(g.node_id.tolist())
    cities = {k:load_map_city(root,k,config) for k in sorted(set(region.loc[list(required),'city']))}
    selections = {i:selection(region.loc[i],memberships[i],cities[region.loc[i,'city']]) for i in required}
    for i in required:
        selections[i]['stats'] = stats.loc[i]
    folders = ('maps', 'context_maps', 'amenity_comparisons', 'amenity_sd_comparisons', 'street_network_comparisons')
    for folder in folders:
        (out/folder).mkdir(parents=True, exist_ok=True)
    for label,search,ids in groups:
        chosen = [selections[i] for i in ids]; stem = f'{label}__{search}'
        title = f'{label} | {short_city_name(chosen[0]["row"].city, config)} to {short_city_name(search, config)}'
        draw_zoom(chosen,config,title,out/'maps'/f'{stem}.png',zoom_scale)
        draw_context(chosen,config,title,out/'context_maps'/f'{stem}.png')
        draw_amenities(chosen,config,title,out/'amenity_comparisons'/f'{stem}.png','mean')
        draw_amenities(chosen,config,title,out/'amenity_sd_comparisons'/f'{stem}.png','sd')
        draw_street_network(chosen,title,out/'street_network_comparisons'/f'{stem}.png')
        log(f'Plotted {stem}')
    return len(groups)


def replot_results(args, root):
    result = args.replot_results.expanduser().resolve()
    if not (result/'COMPLETE.txt').is_file():
        raise ValueError('Expected a completed simplified Experiment A result directory.')
    settings = json.loads((result/'settings.json').read_text())
    if settings.get('design') != 'simplified_A' or settings.get('status') != 'complete':
        raise ValueError('Replotting requires results from this simplified script; rerun matching first.')
    sys.path.insert(0,str(root))
    from pipeline.pipeline_common import load_config
    config = load_config(result/'config_snapshot.txt')
    out = safe_out(root,args.output,result/'revised_maps')
    count = plot_saved_matches(root,result,config,settings,out,args.zoom_scale)
    save_json(out/'settings.json',dict(source=str(result),zoom_scale=args.zoom_scale))
    (out/'COMPLETE.txt').write_text(f'Generated {count*5} figures.\n')
    log(f'DONE: {out}')


def run(args,root,config):
    known=places(config)
    query_key=args.query_city; search_keys=args.search_city
    if query_key in search_keys or len(set(search_keys))!=len(search_keys):
        raise ValueError('Use distinct query and search cities.')
    for key in [query_key,*search_keys]:
        if key not in known: raise ValueError(f'{key}: unknown configured city.')
        need_files(paths(root,key,config),('poi','graph','feather','feather_new'))
    if args.order not in config['orders']: raise ValueError(f'Order {args.order} not configured: {config["orders"]}')
    if min(args.radius,args.min_nodes,args.chunk_size)<1 or args.query_pool<5 or args.candidates<2 or args.max_attempts<0 or args.seed<0:
        raise ValueError('Invalid counts, radius, attempts or seed.')
    if not 0<args.max_overlap<=1: raise ValueError('Invalid overlap limit.')
    out=safe_out(root,args.output,Path('output/subgraph_similarity')/f'experiment_A_simple_h{args.radius}_seed{args.seed}')
    log(f'Output: {out}')
    log('Three methods; full variant; mean pooling; unstandardised MAE; independent top-1 matching.')
    save_json(out/'settings.json',dict(experiment='A',design='simplified_A',arguments=vars(args),root=str(root),query_city=query_key,search_cities=search_keys,
                variants=[VARIANT],pooling=['mean'],order=args.order,eval_points=config['eval_points'],theta_max=config.get('theta_max'),
                clip_buffer_m=config['CLIP_BUFFER_M'],categories=list(config['resolved_categories']),
                extraction='bounded BFS on retained unweighted adjacency',
                query_selection='original five percentile targets (10,30,50,70,90); retain Q1,Q3,Q5 only',
                embeddings='existing full-city embeddings; no recalculation',
                similarity='unstandardised mean absolute difference across all mean-pooled features',
                distance_units={'baseline':'metres','feather':'dimensionless','feather_new':'dimensionless'},
                descriptive_statistics='unique selected regions only; no influence on matching; population SD; POI clipping as original pipeline',
                degree='distinct retained neighbours in full retained city graph',
                edge_lengths='stored length in metres, all internal cached undirected edges including parallel edges, excluding self-loops',
                zoom_scale=args.zoom_scale,status='started'))
    (out/'config_snapshot.txt').write_bytes((root/'input/config.txt').read_bytes())
    cities={}; regions={}; feature_sets={}; sampling=[]
    for i,key in enumerate([query_key,*search_keys]):
        city=load_city(root,key,config)
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,i]))
        role='query_pool' if i==0 else 'candidate'
        rs,meta=sample_regions(city,role,args.query_pool if i==0 else args.candidates,args.radius,rng,
                               args.min_nodes,args.max_overlap,1.0,None,args.max_attempts)
        sampling.append(meta)
        if i==0:
            rs,table=select_queries(city,rs,5)
            table.to_csv(out/'query_selection.csv',index=False)
        elif len(rs)<2:
            raise ValueError(f'{key}: fewer than two distinct candidates.')
        for r in rs: describe_region(city,r)
        feature_sets[key]=pool_city_regions(root,city,rs,config,args.order,args.chunk_size)
        cities[key]=city; regions[key]=rs
        gc.collect()
    all_regions=[r for key in [query_key,*search_keys] for r in regions[key]]
    pd.DataFrame(sampling).to_csv(out/'sampling.csv',index=False)
    pd.DataFrame([dict(region_id=r.id,city=r.city,role=r.role,query_label=r.query_label,target_percentile=r.target_percentile,target_score_m=r.target_score_m,
                       center_node_id=cities[r.city].ids[r.center],center_lon=cities[r.city].lonlat[r.center,0],center_lat=cities[r.city].lonlat[r.center,1],**r.metrics) for r in all_regions]).to_csv(out/'regions.csv',index=False)
    with (out/'region_memberships.csv').open('w',encoding='utf-8') as f:
        f.write('region_id,node_id\n')
        for r in all_regions:
            f.writelines(f'{r.id},{cities[r.city].ids[i]}\n' for i in r.nodes)
    if args.save_features:
        merged={m:np.concatenate([feature_sets[key][m] for key in [query_key,*search_keys]],axis=0) for m in METHODS}
        write_feature_tables(out,all_regions,merged,list(config['resolved_categories']),config['eval_points'],args.order)
        del merged
    rank_rows=[]; match_rows=[]
    for key in search_keys:
        a,b=do_matching(regions[query_key],regions[key],feature_sets[query_key],feature_sets[key])
        rank_rows.extend(a); match_rows.extend(b)
        log(f'Matched query regions independently against {key}.')
    pd.DataFrame(rank_rows).to_csv(out/'rankings.csv',index=False)
    matches=pd.DataFrame(match_rows)
    stats=selected_statistics(root,config,cities,regions,matches)
    stats.to_csv(out/'neighbourhood_statistics.csv',index=False)
    matches=add_match_differences(matches,stats,list(config['resolved_categories']))
    matches.to_csv(out/'top_matches.csv',index=False)
    if not args.no_plots:
        settings=json.loads((out/'settings.json').read_text())
        del cities, regions, feature_sets, all_regions, rank_rows, match_rows, matches, stats
        gc.collect()
        plot_saved_matches(root,out,config,settings,out,args.zoom_scale)
    mark_complete(out,'Simplified Experiment A completed.')
    log(f'DONE: {out}')

def mark_complete(out,message):
    settings=out/'settings.json'
    data=json.loads(settings.read_text()); data['status']='complete'; save_json(settings,data)
    (out/'COMPLETE.txt').write_text(message+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--replot-results',type=Path,help='Regenerate figures from completed simplified results.')
    p.add_argument('--zoom-scale',choices=['shared','individual'],default='shared')
    p.add_argument('--query-city',default='copenhagen_municipality_denmark')
    p.add_argument('--search-city',nargs='+',default=['amsterdam_north_holland_netherlands','surprise_arizona_usa'])
    p.add_argument('--radius',type=int,default=25)
    p.add_argument('--query-pool',type=int,default=500)
    p.add_argument('--candidates',type=int,default=500)
    p.add_argument('--order',type=int,default=7)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-nodes',type=int,default=30)
    p.add_argument('--max-overlap',type=float,default=.85)
    p.add_argument('--max-attempts',type=int,default=5000,help='Maximum attempted centres per city; 0 means all vertices.')
    p.add_argument('--chunk-size',type=int,default=1000)
    p.add_argument('--output',type=Path)
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--save-features',action='store_true',help='Optionally export the mean-pooled feature vectors.')
    args=p.parse_args(); root=args.root.expanduser().resolve()
    if args.replot_results is not None:
        if args.no_plots: p.error('--replot-results cannot be combined with --no-plots')
        replot_results(args,root)
        return
    run(args,root,config_load(root))

if __name__=='__main__':
    main()
