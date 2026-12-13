#!/usr/bin/env python3
"""Experiment A: contextual urban-neighbourhood matching using saved FEATHER data.

Read-only with respect to the existing pipeline. Python 3.10+; run via pixi.
Ranks candidates using unstandardised mean absolute difference (MAE) only.
Generates tight neighbourhood maps and whole-municipality context maps.
Use --replot-results to regenerate maps from an existing completed run.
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
from scipy.stats import spearmanr, rankdata
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ('r_categoryAll_evalAll', 'r_categoryMean_evalAll',
            'r_categoryAll_evalMean', 'r_categoryMean_evalMean')
POOLS = ('mean', 'std', 'mean_std')
METHODS = ('baseline', 'feather', 'feather_new')
BASE = 'raw_distances'
EPS = 1e-10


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
        'feather': embed / 'feather' / VARIANTS[0] / city / f'{city}_feather_embeddings.csv',
        'feather_new': embed / VARIANTS[0] / city / f'{city}_feather_embeddings.csv',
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


def pools(mean, second):
    std = np.sqrt(np.maximum(second - mean*mean,0))
    return {'mean':mean, 'std':std, 'mean_std':np.concatenate([mean,std],axis=1)}


def make_variants(values, cats, points):
    # Selected order only. Original full schema: real/imaginary, category, point.
    x = values.reshape(len(values),2,len(cats),points)
    # The repository's reduced variants use alphabetically sorted categories.
    ordered = x[:,:,np.argsort(cats),:]
    return {VARIANTS[0]:values,
            VARIANTS[1]:ordered.mean(axis=2).reshape(len(x),2*points),
            VARIANTS[2]:ordered.mean(axis=3).reshape(len(x),2*len(cats)),
            VARIANTS[3]:ordered.mean(axis=(2,3)).reshape(len(x),2)}


def feature_names(cats, points, order, variant):
    # Match the column ordering of the pipeline full and reduced variants.
    components=('real','imaginary')
    cs=['categoryMean'] if 'categoryMean' in variant else (sorted(cats) if variant==VARIANTS[2] else cats)
    ps=['Mean'] if 'evalMean' in variant else list(range(1,points+1))
    return [f'r{order}_{c}_eval{p}_{part}' for part in components for c in cs for p in ps]


def stream_embeddings(path, city, W, config, order, variants, chunk_size):
    cats = city.categories; points = config['eval_points']
    expected = feature_names(cats,points,order,VARIANTS[0])
    header = list(pd.read_csv(path,nrows=0).columns)
    actual = [c for c in header if c.startswith(f'r{order}_')]
    if not header or header[0]!='node_id' or set(expected)!=set(actual) or len(actual)!=len(expected):
        raise ValueError(f'{path}: r={order} columns disagree with category/evaluation config.')
    sizes = {v:len(feature_names(cats,points,order,v)) for v in variants}
    sums = {v:np.zeros((W.shape[0],sizes[v])) for v in variants}
    sqs = {v:np.zeros_like(sums[v]) for v in variants}
    idmap = {node:i for i,node in enumerate(city.ids)}
    seen = np.zeros(len(city.ids),dtype=bool)
    # CSC makes repeated column subsetting cheap; each CSV read only once.
    Wc = W.tocsc()
    for chunk in pd.read_csv(path,usecols=['node_id',*expected],dtype={'node_id':str},chunksize=chunk_size):
        ids = chunk.node_id
        pos = ids.map(idmap)
        if ids.isna().any() or ids.duplicated().any() or pos.isna().any():
            raise ValueError(f'{path}: duplicate/missing/unexpected node ID.')
        pos=pos.to_numpy(dtype=np.int64)
        if seen[pos].any(): raise ValueError(f'{path}: repeated node ID across chunks.')
        seen[pos]=True
        vals=chunk[expected].to_numpy(dtype=float)
        if not np.isfinite(vals).all(): raise ValueError(f'{path}: nonfinite embedding.')
        sub = Wc[:,pos].tocsr()
        if sub.nnz == 0: continue
        used = np.asarray(sub.getnnz(axis=0)).ravel()>0
        vals=vals[used]; sub=sub[:,used]
        for variant, data in make_variants(vals,cats,points).items():
            if variant not in sums: continue
            sums[variant] += sub @ data
            sqs[variant] += sub @ np.square(data)
    if not seen.all(): raise ValueError(f'{path}: {int((~seen).sum())} retained node IDs missing.')
    log(f'Pooled {path} from {int(seen.sum()):,} nodes.')
    return {v:pools(sums[v],sqs[v]) for v in variants}


def pool_city_regions(root, city, regions, config, order, variants, chunk_size):
    W=members_matrix(regions,len(city.ids))
    base=pools(W @ city.raw,W @ np.square(city.raw))
    result={('baseline',BASE,p):value for p,value in base.items()}
    ps=paths(root,city.key,config)
    need_files(ps,('feather','feather_new'))
    for method in METHODS[1:]:
        result.update({(method,v,p):value for v,d in stream_embeddings(ps[method],city,W,config,order,variants,chunk_size).items() for p,value in d.items()})
    return result



def distances(q, c):
    """Mean absolute difference between each pair of pooled feature vectors.

    Use the original pooled values, without standardisation or feature removal.
    The baseline is measured in metres; embedding distances are dimensionless.
    The second return value describes candidate variation for diagnostics only.
    """
    q = np.asarray(q, dtype=float)
    c = np.asarray(c, dtype=float)
    if q.ndim != 2 or c.ndim != 2 or q.shape[1] != c.shape[1] or q.shape[1] == 0:
        raise ValueError('Query and candidate vectors must have matching, nonempty feature dimensions.')
    if not len(q) or not len(c) or not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('Query and candidate feature matrices must be nonempty and finite.')
    from scipy.spatial.distance import cdist
    # Manhattan distance divided by the full vector dimension is the MAE.
    # Constant candidate dimensions are included, even if all candidates tie.
    d = cdist(q, c, metric='cityblock') / q.shape[1]
    nonconstant = int(np.count_nonzero(c.std(axis=0, ddof=0) > EPS))
    return d, nonconstant


def rank_indices(d, candidate_ids):
    chosen=np.arange(len(d))
    # Deterministic tie break only for presenting the top-k list. Spearman
    # uses actual tied ranks, and ties at the cutoff are recorded separately.
    return chosen[np.lexsort((np.asarray(candidate_ids)[chosen],d[chosen]))]


def ties_at(d, ordering, k):
    if len(ordering)<=k: return False
    return bool(np.isclose(d[ordering[k-1]],d[ordering[k]],rtol=1e-10,atol=1e-12))



def write_feature_tables(out, regions, features, cats, points, order):
    ids=[r.id for r in regions]
    for (m,v,p),data in features.items():
        names=cats if m=='baseline' else feature_names(cats,points,order,v)
        if p=='mean_std': names=[f'{stat}__{c}' for stat in ('mean','std') for c in names]
        folder=out/'features'/m/v; folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(data,index=pd.Index(ids,name='region_id'),columns=names).to_csv(folder/f'{p}.csv')



def safe_out(root, out, default):
    out=(root/default if out is None else Path(out).expanduser().resolve())
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Choose a new --output directory to avoid mixing runs.')
    out.mkdir(parents=True,exist_ok=True)
    return out


def save_json(path, data):
    path.write_text(json.dumps(data,indent=2,default=str)+'\n',encoding='utf-8')



def describe_region(city, region):
    """Only size and raw accessibility metadata needed to interpret Experiment A."""
    ix = region.nodes
    center = city.coords[region.center]
    mean = city.raw[ix].mean(axis=0)
    region.metrics = {
        'vertices': len(ix),
        'city_fraction': len(ix) / len(city.ids),
        'extent_radius_m': float(np.linalg.norm(city.coords[ix] - center, axis=1).max()),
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
    log('Selected queries: ' + ', '.join(f'{r.query_label}: {city.raw[r.nodes].mean():.1f} m (p{r.target_percentile:g})' for r in selected))
    return selected, pd.DataFrame({'center_node_id': [city.ids[r.center] for r in pool],
                                   'accessibility_mean_m': scores,
                                   'vertices': [len(r.nodes) for r in pool],
                                   'selected_query': [r.query_label for r in pool]})


def do_matching(query, candidates, qf, cf, variants, pool_names, top_k, cats):
    """Rank all candidates independently per representation and search city."""
    cid = [r.id for r in candidates]
    n = len(cid)
    if n < 2:
        raise ValueError('Need at least two candidates per search city.')
    k = min(top_k, n)
    configs = ([('baseline', BASE, p) for p in pool_names] +
               [(m, v, p) for m in METHODS[1:] for v in variants for p in pool_names])
    all_d, dims = {}, {}
    for key in configs:
        all_d[key], dims[key] = distances(qf[key], cf[key])
    rank_rows, match_rows, agreement = [], [], []
    for qi, q in enumerate(query):
        for key in configs:
            method, variant, pool = key
            d = all_d[key][qi]
            ordered = rank_indices(d, cid)
            bd = all_d[('baseline', BASE, pool)][qi]
            base_order = rank_indices(bd, cid)
            base_ranks = rankdata(bd, method='average')
            valid = np.ptp(d) > EPS and np.ptp(bd) > EPS
            rho = float(spearmanr(d, bd).statistic) if valid else np.nan
            info = dict(query_id=q.id, query_label=q.query_label, query_city=q.city,
                        search_city=candidates[0].city, method=method, variant=variant, pooling=pool,
                        candidate_count=n, feature_dimensions=qf[key].shape[1],
                        nonconstant_dimensions=dims[key])
            if method != 'baseline':
                overlap = len(set(ordered[:k]) & set(base_order[:k]))
                agreement.append(dict(**info, k=k, top1_agreement=int(ordered[0] == base_order[0]),
                                      top_k_overlap_count=overlap, top_k_overlap=overlap/k,
                                      spearman_rho=rho, top_match_baseline_rank=float(base_ranks[ordered[0]]),
                                      tie_at_top_1=ties_at(d, ordered, 1), baseline_tie_at_top_1=ties_at(bd, base_order, 1),
                                      tie_at_top_k=ties_at(d, ordered, k), baseline_tie_at_top_k=ties_at(bd, base_order, k),
                                      constant_representation=dims[key]==0,
                                      constant_baseline=dims[('baseline',BASE,pool)]==0))
            for rank, ci in enumerate(ordered, 1):
                row = dict(**info, rank=rank, candidate_id=cid[ci], distance=float(d[ci]),
                           matched_pool_baseline_rank=float(base_ranks[ci]))
                rank_rows.append(row)
                if rank <= k:
                    c = candidates[ci]
                    mean_mae = np.mean([abs(q.metrics[f'poi_mean__{cat}'] - c.metrics[f'poi_mean__{cat}']) for cat in cats])
                    match_rows.append(dict(**row,
                                           query_accessibility_m=q.metrics['accessibility_mean_m'],
                                           match_accessibility_m=c.metrics['accessibility_mean_m'],
                                           poi_mean_mae_m=float(mean_mae),
                                           query_vertices=len(q.nodes), match_vertices=len(c.nodes),
                                           query_extent_radius_m=q.metrics['extent_radius_m'],
                                           match_extent_radius_m=c.metrics['extent_radius_m']))
    return rank_rows, match_rows, agreement


SHORT = {'copenhagen_municipality_denmark': 'Copenhagen',
         'amsterdam_north_holland_netherlands': 'Amsterdam',
         'surprise_arizona_usa': 'Surprise, AZ'}
LABELS = ['Query', 'Baseline', 'FEATHER', 'FEATHER_new']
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
        ax.set_title(f'{label} - {short_city_name(row.city,config)}\n{int(row.vertices):,} nodes | mean {row.accessibility_mean_m:.0f} m',fontsize=10)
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
        ax.set_title(f'{label} - {short_city_name(row.city,config)}\n{int(row.vertices):,} selected nodes',fontsize=10)
    # Figure-level title describes the legend; keep axes uncluttered.
    fig.suptitle(title+'\nGrey: city graph | Blue: selected subgraph | Star: centre vertex',fontsize=11)
    fig.savefig(path,dpi=240,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)



def draw_amenities(selected,config,title,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cats=list(config['resolved_categories'])
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    x=np.arange(len(cats)); width=.2
    for i,(s,label) in enumerate(zip(selected,LABELS)):
        row=s['row']
        ax.bar(x+(i-1.5)*width,[row[f'poi_mean__{c}'] for c in cats],width,label=label)
    ax.set(xticks=x,xticklabels=[c.replace('_',' ') for c in cats],
           ylabel='Mean clipped POI distance (m)',
           ylim=(0,config['CLIP_BUFFER_M']*1.03),
           title=f"{title} | {short_city_name(selected[1]['row'].city,config)}")
    ax.tick_params(axis='x',labelrotation=35)
    for lab in ax.get_xticklabels(): lab.set_ha('right')
    ax.legend(ncol=2)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def plot_saved_matches(root,result,config,settings,out,variant,pooling,zoom_scale,
                       include_amenities=True):
    """Plot exact saved top matches, without reading any embedding CSVs."""
    region=pd.read_csv(result/'regions.csv',dtype={'region_id':str,'center_node_id':str}).set_index('region_id',verify_integrity=True)
    matches=pd.read_csv(result/'top_matches.csv',dtype={'query_id':str,'candidate_id':str})
    matches=matches[(matches['rank']==1)&(matches.pooling==pooling)&
                    (((matches.method=='baseline')&(matches.variant=='raw_distances'))|
                     ((matches.method.isin(METHODS[1:]))&(matches.variant==variant)))]
    groups=[]
    for q in region[region.role=='query'].sort_values('query_label').itertuples():
        for search in settings['search_cities']:
            sub=matches[(matches.query_id==q.Index)&(matches.search_city==search)]
            if len(sub)!=3 or set(sub.method)!=set(METHODS):
                raise ValueError(f'Missing/duplicate rank-one matches: {q.Index}, {search}')
            ids=[q.Index]+[sub.loc[sub.method==m,'candidate_id'].iloc[0] for m in METHODS]
            if any(region.loc[i,'city']!=search or region.loc[i,'role']!='candidate' for i in ids[1:]):
                raise ValueError('Candidate city/role mismatch')
            groups.append((q.query_label,search,ids))
    if not groups: raise ValueError('No saved query/match groups')
    required={i for _,_,ids in groups for i in ids}
    memberships={i:[] for i in required}
    for chunk in pd.read_csv(result/'region_memberships.csv',dtype={'region_id':str,'node_id':str},chunksize=250000):
        for rid,g in chunk[chunk.region_id.isin(required)].groupby('region_id',sort=False):
            memberships[rid].extend(g.node_id.tolist())
    cities={k:load_map_city(root,k,config) for k in sorted(set(region.loc[list(required),'city']))}
    selections={i:selection(region.loc[i],memberships[i],cities[region.loc[i,'city']]) for i in required}
    (out/'maps').mkdir(parents=True,exist_ok=True); (out/'context_maps').mkdir()
    if include_amenities:
        (out/'amenity_comparisons').mkdir()
    for label,search,ids in groups:
        chosen=[selections[i] for i in ids]; stem=f'{label}__{search}'
        title=f'{label} | {pooling} | {variant}'
        draw_zoom(chosen,config,title,out/'maps'/f'{stem}.png',zoom_scale)
        draw_context(chosen,config,title,out/'context_maps'/f'{stem}.png')
        if include_amenities:
            draw_amenities(chosen,config,title,out/'amenity_comparisons'/f'{stem}.png')
        log(f'Plotted {stem}')
    return len(groups)



def replot_results(args,root):
    """Regenerate only maps using a completed Experiment A directory."""
    result=args.replot_results.expanduser().resolve()
    if not (result/'COMPLETE.txt').is_file():
        raise ValueError('Expected a completed Experiment A result directory.')
    settings=json.loads((result/'settings.json').read_text())
    if settings.get('experiment')!='A' or settings.get('status')!='complete':
        raise ValueError('Expected completed Experiment A settings.')
    if not (result/'top_matches.csv').is_file():
        raise ValueError('No saved matches. This may be a sampling-only run.')
    sys.path.insert(0,str(root))
    from pipeline.pipeline_common import load_config
    config=load_config(result/'config_snapshot.txt')
    variant=args.plot_variant or settings['plot_variant']
    pooling=args.plot_pooling or settings['plot_pooling']
    if variant not in settings['variants'] or pooling not in settings['pooling']:
        raise ValueError('Requested variant/pooling was not part of this run.')
    out=safe_out(root,args.output,result/'revised_maps')
    count=plot_saved_matches(root,result,config,settings,out,variant,pooling,
                             args.zoom_scale,include_amenities=False)
    save_json(out/'settings.json',dict(source=str(result),variant=variant,pooling=pooling,
              zoom_scale=args.zoom_scale,context='full municipality graph including excluded nodes, excluding download buffer; straight adjacency segments'))
    (out/'COMPLETE.txt').write_text(f'Generated {count} zoomed and {count} context maps.\n')
    log(f'DONE: {out}')


def run(args,root,config):
    known=places(config)
    query_key=args.query_city; search_keys=args.search_city
    if query_key in search_keys or len(set(search_keys))!=len(search_keys):
        raise ValueError('Use distinct query and search cities.')
    for key in [query_key,*search_keys]:
        if key not in known: raise ValueError(f'{key}: unknown configured city. Use --list-cities.')
        need_files(paths(root,key,config),('poi','graph') if args.sample_only else ('poi','graph','feather','feather_new'))
    if args.order not in config['orders']: raise ValueError(f'Order {args.order} not configured: {config["orders"]}')
    if min(args.radius,args.queries,args.query_pool,args.candidates,args.min_nodes,args.top_k,args.chunk_size)<1:
        raise ValueError('Counts and radius must be positive.')
    if args.query_pool<args.queries or args.candidates<2 or args.max_attempts<0 or args.seed<0:
        raise ValueError('Need query_pool >= queries, candidates >= 2, and nonnegative attempts and seed.')
    if not 0<args.max_overlap<=1: raise ValueError('Invalid overlap limit.')
    variants=VARIANTS if args.variants==['all'] else tuple(args.variants)
    pool_names=POOLS if args.pooling==['all'] else tuple(args.pooling)
    if not variants or any(v not in VARIANTS for v in variants) or len(set(variants))!=len(variants): raise ValueError('Use --variants all or unique full variant names.')
    if not pool_names or any(p not in POOLS for p in pool_names) or len(set(pool_names))!=len(pool_names): raise ValueError('Use --pooling all or unique pooling names.')
    plot_variant=args.plot_variant or variants[0]
    plot_pool=args.plot_pooling or ('mean_std' if 'mean_std' in pool_names else pool_names[0])
    if plot_variant not in variants or plot_pool not in pool_names: raise ValueError('Plot variant/pooling must be in run selections.')
    out=safe_out(root,args.output,Path('output/subgraph_similarity')/f'experiment_A_h{args.radius}_seed{args.seed}')
    log(f'Output: {out}')
    log('Similarity: mean absolute difference (MAE), without standardisation.')
    save_json(out/'settings.json',dict(experiment='A',arguments=vars(args),root=str(root),query_city=query_key,search_cities=search_keys,
                variants=variants,pooling=pool_names,order=args.order,eval_points=config['eval_points'],theta_max=config.get('theta_max'),
                clip_buffer_m=config['CLIP_BUFFER_M'],categories=list(config['resolved_categories']),
                extraction='bounded BFS on retained unweighted adjacency',
                query_selection='distinct sampled regions nearest ordered percentiles of mean clipped POI distance',
                embeddings='existing full-city embeddings, aggregate at vertex level before pooling',
                similarity='mean absolute difference (MAE) on original pooled feature vectors; no standardisation or feature removal',
                distance_units={'baseline':'metres','feather':'dimensionless','feather_new':'dimensionless'},
                nonconstant_dimensions_note='candidate variation diagnostic only; all feature dimensions included in MAE',
                plot_variant=plot_variant,plot_pooling=plot_pool,zoom_scale=args.zoom_scale,status='started'))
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
            rs,table=select_queries(city,rs,args.queries)
            table.to_csv(out/'query_selection.csv',index=False)
        elif len(rs)<2:
            raise ValueError(f'{key}: fewer than two distinct candidates.')
        for r in rs: describe_region(city,r)
        if not args.sample_only:
            features=pool_city_regions(root,city,rs,config,args.order,variants,args.chunk_size)
            feature_sets[key]={k:v for k,v in features.items() if k[2] in pool_names}
        cities[key]=city; regions[key]=rs
        log(f'{key}: median extent {np.median([r.metrics["extent_radius_m"] for r in rs]):.0f} m; median vertices {np.median([len(r.nodes) for r in rs]):.0f}; largest city fraction {max(r.metrics["city_fraction"] for r in rs):.1%}')
        if max(r.metrics['city_fraction'] for r in rs)>.5:
            log('WARNING: some neighbourhoods include more than 50% of retained city vertices.')
        gc.collect()
    all_regions=[r for key in [query_key,*search_keys] for r in regions[key]]
    pd.DataFrame(sampling).to_csv(out/'sampling.csv',index=False)
    pd.DataFrame([dict(region_id=r.id,city=r.city,role=r.role,query_label=r.query_label,target_percentile=r.target_percentile,target_score_m=r.target_score_m,
                       center_node_id=cities[r.city].ids[r.center],center_lon=cities[r.city].lonlat[r.center,0],center_lat=cities[r.city].lonlat[r.center,1],**r.metrics) for r in all_regions]).to_csv(out/'regions.csv',index=False)
    with (out/'region_memberships.csv').open('w',encoding='utf-8') as f:
        f.write('region_id,node_id\n')
        for r in all_regions:
            f.writelines(f'{r.id},{cities[r.city].ids[i]}\n' for i in r.nodes)
    if args.sample_only:
        mark_complete(out,'Sampling completed (no matching requested).'); return
    if args.save_features:
        merged={k:np.concatenate([feature_sets[key][k] for key in [query_key,*search_keys]],axis=0) for k in feature_sets[query_key]}
        write_feature_tables(out,all_regions,merged,list(config['resolved_categories']),config['eval_points'],args.order)
    rank_rows=[]; match_rows=[]; agrees=[]
    for key in search_keys:
        a,b,c=do_matching(regions[query_key],regions[key],feature_sets[query_key],feature_sets[key],variants,pool_names,args.top_k,list(config['resolved_categories']))
        rank_rows.extend(a); match_rows.extend(b); agrees.extend(c)
        log(f'Matched query regions against {key}.')
    ranks=pd.DataFrame(rank_rows); matches=pd.DataFrame(match_rows); agreement=pd.DataFrame(agrees)
    ranks.to_csv(out/'rankings.csv',index=False)
    matches.to_csv(out/'top_matches.csv',index=False)
    agreement.to_csv(out/'rank_agreement.csv',index=False)
    agreement.groupby(['search_city','method','variant','pooling'],as_index=False).agg(
        queries=('query_id','size'),top1_agreement_rate=('top1_agreement','mean'),
        mean_top_k_overlap=('top_k_overlap','mean'),mean_spearman_rho=('spearman_rho','mean'),
        valid_spearman_queries=('spearman_rho','count'),
        tied_top1_queries=('tie_at_top_1','sum'),baseline_tied_top1_queries=('baseline_tie_at_top_1','sum'),
        tied_top_k_queries=('tie_at_top_k','sum'),baseline_tied_top_k_queries=('baseline_tie_at_top_k','sum'),
        constant_queries=('constant_representation','sum'),constant_baseline_queries=('constant_baseline','sum')).to_csv(out/'agreement_summary.csv',index=False)
    if not args.no_plots:
        settings=json.loads((out/'settings.json').read_text())
        # Release matching-only objects before loading the whole municipality maps.
        del cities, regions, feature_sets, all_regions, rank_rows, match_rows, agrees, ranks, matches, agreement
        gc.collect()
        plot_saved_matches(root,out,config,settings,out,plot_variant,plot_pool,args.zoom_scale)
    mark_complete(out,'Experiment A completed.')
    log(f'DONE: {out}')


def mark_complete(out,message):
    settings=out/'settings.json'
    data=json.loads(settings.read_text()); data['status']='complete'; save_json(settings,data)
    (out/'COMPLETE.txt').write_text(message+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--replot-results',type=Path,help='Only regenerate maps for an existing completed Experiment A directory.')
    p.add_argument('--zoom-scale',choices=['shared','individual'],default='shared',help='Use a common physical scale or zoom independently for each neighbourhood.')
    p.add_argument('--list-cities',action='store_true')
    p.add_argument('--query-city',default='copenhagen_municipality_denmark')
    p.add_argument('--search-city',nargs='+',default=['amsterdam_north_holland_netherlands','surprise_arizona_usa'])
    p.add_argument('--radius',type=int,default=25)
    p.add_argument('--queries',type=int,default=5)
    p.add_argument('--query-pool',type=int,default=500)
    p.add_argument('--candidates',type=int,default=500)
    p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--order',type=int,default=7)
    p.add_argument('--variants',nargs='+',default=['all'])
    p.add_argument('--pooling',nargs='+',default=['all'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-nodes',type=int,default=30)
    p.add_argument('--max-overlap',type=float,default=.85)
    p.add_argument('--max-attempts',type=int,default=5000,help='Maximum attempted centres per city; 0 means all vertices.')
    p.add_argument('--chunk-size',type=int,default=1000)
    p.add_argument('--output',type=Path)
    p.add_argument('--sample-only',action='store_true',help='Optional radius check without reading embeddings.')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--save-features',action='store_true',help='Optionally export pooled feature vectors.')
    p.add_argument('--plot-variant',choices=VARIANTS)
    p.add_argument('--plot-pooling',choices=POOLS)
    args=p.parse_args(); root=args.root.expanduser().resolve()
    if args.replot_results is not None:
        if args.no_plots or args.sample_only or args.list_cities:
            p.error('--replot-results cannot be combined with --no-plots, --sample-only or --list-cities')
        replot_results(args,root)
        return
    config=config_load(root)
    if args.list_cities:
        for key in sorted(places(config)):
            ps=paths(root,key,config); missing=[k for k,p in ps.items() if not p.is_file()]
            print(f'{"READY" if not missing else "MISSING " + ",".join(missing):30s} {key}')
    else: run(args,root,config)


if __name__=='__main__':
    main()
