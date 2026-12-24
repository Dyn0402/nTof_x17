"""digi_flow.py -- the same row-level flow (all rows, gated, |tan|<0.5) on digitised Geant4, all events and triggered ones, by number of true leptons"""
from lib import *; import json,sys
G='/media/ucla/work/ntof_pass2/g4_sim/'
P=pd.read_parquet(G+'same_arm/out/g4_pairs.parquet'); S=pd.read_parquet(G+'same_arm/out/g4_singles.parquet'); print(S.columns.tolist()); print(S.head(3).to_string()); 
for a in 'AC':
    R=pd.read_parquet(G+f'g4_{a}_ear2_he055e49_pass2.parquet'); 
    if a=='A': print(R.columns.tolist()); print(R[['file','eventID','tracks_json']].head(3).to_string())
    if 'kind' in R: print(R.kind.value_counts().to_dict())
    def f(js):
        by={}
        for pl,t,p0,tan,g,sp in (json.loads(js) if isinstance(js,str) else []): by.setdefault(t,{})[pl]=(p0,tan,g)
        by={k:v for k,v in by.items() if k>=0 and len(v)==2}
        g=[v['x'][2] and v['y'][2] for v in by.values()]; t=[g_ and abs(v['x'][1])<.5 and abs(v['y'][1])<.5 for g_,v in zip(g,by.values())]
        return len(by),sum(g),sum(t)
    n=np.array([f(j) for j in R.tracks_json]); R['nall'],R['ng'],R['nt']=n.T
    s=S[(S.arm==a)]; k=s.groupby(['file','event']).agg(nl=('tu','size'),nl5=('tu',lambda x:0),trig=('trig','max')); s5=s[(s.tu.abs()<.5)&(s.tv.abs()<.5)].groupby(['file','event']).size(); k['nl5']=s5; k=k.fillna(0).reset_index().rename(columns={'event':'eventID'})
    print('file ids digi',R.file.iloc[0],'singles',k.file.iloc[0]); R['fk']=R.file.astype(str).str.extract(r'(\d+)$')[0].astype(int); k['fk']=k.file.astype(str).str.extract(r'(\d+)(?:\D*)$')[0].astype(int)
    M=R.merge(k.drop(columns='file'),on=['fk','eventID'],how='left'); print(a,'matched',M.nl.notna().mean(),'trig',M.trig.fillna(False).astype(bool).sum())
    for lab,g in (('all',M),('trig',M[M.trig.fillna(False).astype(bool)])):
        r=lambda g:pd.Series(dict(n=len(g),**{f'{c}>={i}':(g[c]>=i).sum() for c in('nall','ng','nt') for i in(1,2)}))
        print(lab); print(pd.DataFrame({'all':r(g),**{f'nl={i},nl5={j}':r(g[(g.nl==i)&(g.nl5==j)]) for i,j in((1,0),(1,1),(2,0),(2,1),(2,2))}}).to_string())
