"""Synthetic end-to-end test. Does not read or modify actual thesis data."""
import tempfile
from pathlib import Path
import subprocess
import sys
import pickle
import json
import numpy as np
import pandas as pd
import networkx as nx

from run_experiment import VARIANTS, POOLS, feature_names, make_variants, slug

SCRIPT = Path(__file__).with_name('run_experiment.py')


def main():
    with tempfile.TemporaryDirectory(prefix='feather-subgraphs-test-') as tmp:
        root=Path(tmp)
        (root/'pipeline').mkdir(); (root/'input').mkdir()
        (root/'pipeline'/'pipeline_common.py').write_text('import json\ndef load_config(path):\n    return json.loads(path.read_text())\n')
        names=['Test Copenhagen, Denmark','Test Ghent, Belgium','Test Boston, USA']
        cats=['learning','eating']; points=3
        config={'places':names,'resolved_categories':{c:[] for c in cats},'CLIP_BUFFER_M':2000,'orders':[2,7],'eval_points':points,'theta_max':45}
        (root/'input'/'config.txt').write_text(json.dumps(config))
        rng=np.random.default_rng(42)
        source={}; poi={}
        for k,name in enumerate(names):
            city=slug(name)
            ids=np.arange(10000+k*100,10000+k*100+100,dtype=int)
            g=nx.MultiGraph(); g.graph['crs']='EPSG:4326'
            for i,n in enumerate(ids): g.add_node(int(n),x=12+k+(i%10)*.0005,y=55+(i//10)*.0005)
            for i,n in enumerate(ids):
                if i%10<9: g.add_edge(int(n),int(ids[i+1]),length=32.0+(i%3))
                if i//10<9: g.add_edge(int(n),int(ids[i+10]),length=55.0+(i%5))
            g.add_edge(int(ids[1]),int(ids[2]),length=40.) # parallel edge
            ps=root/'cache'/city; ps.mkdir(parents=True)
            with (ps/'city_graph_walking_buffer_2000m_simplified_undirected.pkl').open('wb') as f: pickle.dump(g,f)
            raw=rng.uniform(100,2300,(100,2)); raw[2,0]=np.nan
            filled=np.where(np.isnan(raw),2000,np.minimum(raw,2000)); keep=np.arange(100)!=0
            df=pd.DataFrame({'node_id':ids,'feather_exclusion':np.where(keep,'','top_outlier'),'average_distance_m':filled.mean(axis=1),**{f'{c}_mean_distance_m':raw[:,i] for i,c in enumerate(cats)}})
            d=root/'output'/'POI_distances'/city; d.mkdir(parents=True)
            df.sample(frac=1,random_state=8).to_csv(d/f'{city}_poi_distances.csv',index=False)
            poi[city]=pd.DataFrame(filled[keep],index=ids[keep].astype(str),columns=cats)
            for m in ['feather','feather_new']:
                vals=rng.uniform(-1,1,(99,2*2*points))
                vals2=rng.uniform(-1,1,(99,2*2*points))
                d=root/'output'/'FEATHER_embeddings'
                if m=='feather': d=d/'feather'
                d=d/VARIANTS[0]/city; d.mkdir(parents=True)
                cols=feature_names(cats,points,7,VARIANTS[0]); cols2=feature_names(cats,points,2,VARIANTS[0])
                df=pd.DataFrame(np.column_stack([vals2,vals]),columns=cols2+cols); df.insert(0,'node_id',ids[keep])
                df.sample(frac=1,random_state=9).to_csv(d/f'{city}_feather_embeddings.csv',index=False)
                # Compute expected reduced values by explicit named feature groups,
                # independently of the production reshape/aggregation routine.
                frame=pd.DataFrame(vals,index=ids[keep].astype(str),columns=cols)
                source[city,m]={VARIANTS[0]:frame}
                for variant in VARIANTS[1:]:
                    reduced={}
                    for component in ('real','imaginary'):
                        if variant==VARIANTS[1]:
                            for point in range(1,points+1):
                                reduced[f'r7_categoryMean_eval{point}_{component}']=frame[[f'r7_{c}_eval{point}_{component}' for c in sorted(cats)]].mean(axis=1)
                        elif variant==VARIANTS[2]:
                            for c in sorted(cats):
                                reduced[f'r7_{c}_evalMean_{component}']=frame[[f'r7_{c}_eval{p}_{component}' for p in range(1,points+1)]].mean(axis=1)
                        else:
                            reduced[f'r7_categoryMean_evalMean_{component}']=frame[[f'r7_{c}_eval{p}_{component}' for c in sorted(cats) for p in range(1,points+1)]].mean(axis=1)
                    source[city,m][variant]=pd.DataFrame(reduced)
        out=root/'run'
        cmd=[sys.executable,str(SCRIPT),'--root',str(root),'--query-city',slug(names[0]),'--search-city',slug(names[1]),slug(names[2]),'--radius','3','--queries','2','--query-pool','12','--candidates','6','--top-k','2','--min-nodes','5','--chunk-size','7','--output',str(out),'--save-features']
        subprocess.run(cmd,check=True)
        assert (out/'COMPLETE.txt').exists()
        regions=pd.read_csv(out/'regions.csv'); membership=pd.read_csv(out/'region_memberships.csv',dtype={'node_id':str})
        for _,r in regions.iterrows():
            ids=membership.loc[membership.region_id==r.region_id,'node_id']; city=r.city
            for m in ['baseline','feather','feather_new']:
                for v in ['raw_distances'] if m=='baseline' else VARIANTS:
                    vals=(poi[city] if m=='baseline' else source[city,m][v]).loc[ids].to_numpy()
                    for p in POOLS:
                        table=pd.read_csv(out/'features'/m/v/f'{p}.csv',index_col='region_id')
                        expected={'mean':vals.mean(0),'std':vals.std(0),'mean_std':np.r_[vals.mean(0),vals.std(0)]}[p]
                        assert np.allclose(table.loc[r.region_id].to_numpy(float),expected,atol=1e-7), (r.region_id,m,v,p)
        for _,r in regions.iterrows():
            with (root/'cache'/r.city/'city_graph_walking_buffer_2000m_simplified_undirected.pkl').open('rb') as f:
                graph=pickle.load(f)
            graph=graph.subgraph([int(n) for n in poi[r.city].index])
            expected={str(n) for n in nx.single_source_shortest_path_length(graph,int(r.center_node_id),cutoff=3)}
            actual=set(membership.loc[membership.region_id==r.region_id,'node_id'])
            assert actual==expected
        selected=regions[regions.role=='query']
        assert len(selected)==2 and selected.query_label.tolist()==['Q1','Q2']
        assert selected.accessibility_mean_m.is_monotonic_increasing
        assert np.allclose(selected.target_percentile,[25,75])
        query_pool=pd.read_csv(out/'query_selection.csv')
        assert len(query_pool)==12
        assert np.allclose(selected.target_score_m,np.percentile(query_pool.accessibility_mean_m,[25,75]))
        rank=pd.read_csv(out/'rankings.csv'); top=pd.read_csv(out/'top_matches.csv'); agree=pd.read_csv(out/'rank_agreement.csv')
        assert len(rank)==2*2*27*6,len(rank)
        assert len(top)==2*2*27*2,len(top)
        assert len(agree)==2*2*24,len(agree)
        assert len(pd.read_csv(out/'agreement_summary.csv'))==2*24
        pooled={(m,v,p):pd.read_csv(out/'features'/m/v/f'{p}.csv',index_col='region_id') for m in ['baseline','feather','feather_new'] for v in (['raw_distances'] if m=='baseline' else VARIANTS) for p in POOLS}
        for (q,c,m,v,p),g in rank.groupby(['query_id','search_city','method','variant','pooling']):
            expected_ids=set(regions.loc[(regions.city==c)&(regions.role=='candidate'),'region_id'])
            assert set(g.candidate_id)==expected_ids
            tab=pooled[m,v,p]
            x=tab.loc[g.candidate_id].to_numpy(); z=tab.loc[q].to_numpy()
            sd=x.std(0); keep=sd>1e-10
            d=np.linalg.norm((x[:,keep]-z[keep])/sd[keep],axis=1)
            assert np.allclose(g.distance,d,atol=1e-6)
            assert g.sort_values('rank').distance.is_monotonic_increasing
        for _,r in agree.iterrows():
            g=rank[(rank.query_id==r.query_id)&(rank.search_city==r.search_city)&(rank.method==r.method)&(rank.variant==r.variant)&(rank.pooling==r.pooling)].sort_values('rank')
            b=rank[(rank.query_id==r.query_id)&(rank.search_city==r.search_city)&(rank.method=='baseline')&(rank.pooling==r.pooling)].sort_values('rank')
            assert r.top1_agreement==int(g.iloc[0].candidate_id==b.iloc[0].candidate_id)
            assert r.top_k_overlap_count==len(set(g.head(2).candidate_id)&set(b.head(2).candidate_id))
        assert len(list((out/'maps').glob('*.png')))==4
        assert len(list((out/'amenity_comparisons').glob('*.png')))==4
        assert np.isfinite(top.poi_mean_mae_m).all()
        assert not any((out/name).exists() for name in ['B_shortlists.csv','paired_differences.csv','summary_B.png','cluster_properties.csv'])
        assert not any(c.startswith(('spatial','edge_length','mean_degree','dead_end')) for c in regions.columns)
        assert json.loads((out/'settings.json').read_text())['experiment']=='A'
        if len(sys.argv)>1:
            import shutil
            dest=Path(sys.argv[1]); dest.mkdir(parents=True,exist_ok=True)
            shutil.copy(next((out/'maps').glob('*.png')),dest/'synthetic_map.png')
            shutil.copy(next((out/'amenity_comparisons').glob('*.png')),dest/'synthetic_amenities.png')
        sample=root/'sample'
        subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),'--query-city',slug(names[0]),'--search-city',slug(names[1]),'--sample-only','--radius','3','--queries','5','--query-pool','12','--candidates','4','--min-nodes','5','--output',str(sample)],check=True)
        sampled=pd.read_csv(sample/'regions.csv')
        assert len(sampled)==9
        assert np.allclose(sampled.loc[sampled.role=='query','target_percentile'],[10,30,50,70,90])
        assert not (sample/'rankings.csv').exists()
        subset=root/'subset'
        subprocess.run([sys.executable,str(SCRIPT),'--root',str(root),'--query-city',slug(names[0]),'--search-city',slug(names[1]),'--radius','3','--queries','1','--query-pool','12','--candidates','4','--min-nodes','5','--pooling','std','--variants',VARIANTS[1],'--no-plots','--output',str(subset)],check=True)
        assert len(pd.read_csv(subset/'rankings.csv'))==12
        assert len(pd.read_csv(subset/'rank_agreement.csv'))==2
        assert not (subset/'features').exists()
        print('PASS: exact pooling and hops, percentile queries, separate searches, all 27 configurations, rank agreement, plots, A only.')

if __name__=='__main__': main()
