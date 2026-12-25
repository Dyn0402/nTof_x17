"""Late (25-76 ms) two-track fraction, data against digitised 12B, split by 'a track is a split child', by separation and by charge ratio. Same selection as pairs/lib.py; data minus nothing (accidentals ~0.03/0.01 %)."""
import pandas as pd,numpy as np,json
H='/media/ucla/work/ntof_pass2/holistic/'; W='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/'
st=json.load(open(W+'strata.json')); T=sum(st.values()); nev=pd.read_parquet(W+'b12_A.parquet',columns=['file']).file.value_counts().to_dict()
X=pd.read_parquet(H+'pairs/cache/sim_tracks.parquet'); X=X[X.dist<10]; X['w']=X.file.map({k:st[k]/T/nev[k] for k in st})
B=pd.read_parquet(H+'pairs/cache/pairs_beam.parquet'); C=pd.read_parquet(H+'pairs/cache/counts_beam.parquet')
for a in 'AC':
    x=X[X.arm==a]; g=x.groupby(['file','eventID']); den=(g.w.first()).sum()
    e=g.agg(n=('match','size'),k=('match','nunique'),w=('w','first'),ch=('split','any')); f=x[x.set_index(['file','eventID']).index.isin(e[e.k>=2].index)]
    f=f.sort_values('q',ascending=False); p=f.groupby(['file','eventID']).agg(w=('w','first'),ch=('split','any'),x1=('p0x','first'),x2=('p0x','nth') if 0 else ('p0x','last'),y1=('p0y','first'),y2=('p0y','last'),q1=('q','first'),q2=('q','last'),d1=('t0','first'),d2=('t0','last'))
    p['sep']=np.hypot(p.x1-p.x2,p.y1-p.y2); p['r']=p.q2/p.q1; p['dt']=(p.d1-p.d2).abs()
    b=B[(B.arm==a)&B.ms.between(25,76)].copy(); N=((C.arm==a)&C.ms.between(25,76)).sum(); b['ch']=(b[['x_split_child1','y_split_child1','x_split_child2','y_split_child2']].fillna(False).astype(bool)).any(axis=1)
    b['r']=np.minimum(b.q_total1,b.q_total2)/np.maximum(b.q_total1,b.q_total2); b['dt']=(b.t01-b.t02).abs(); b['seps']=np.hypot(b.x_local1-b.x_local2,b.y_local1-b.y_local2)
    print(a,'N',N,'data pairs',len(b),'sim pairs',len(p),'low charge share data',(b.low_charge1.fillna(False).astype(bool)|b.low_charge2.fillna(False).astype(bool)).mean().round(3))
    def row(l,mb,mp):
        d=100*mb.sum()/N; ed=100*np.sqrt(mb.sum())/N; s=100*p.w[mp].sum()/den; es=100*np.sqrt((p.w[mp]**2).sum())/den; print(f'  {l:28s} data {d:.4f}+-{ed:.4f}  sim {s:.4f}+-{es:.4f} n={mp.sum():4d} ratio {d/max(s,1e-9):.2f}+-{d/max(s,1e-9)*es/max(s,1e-9):.2f}  diff {d-s:+.3f}')
    row('all',b.r>-1,p.r>-1); row('child',b.ch,p.ch); row('no child',~b.ch,~p.ch)
    for lo,hi in((0,12),(12,24),(24,50),(50,100),(100,200),(200,600)): row(f'sep {lo}-{hi}',b.seps.between(lo,hi),p.sep.between(lo,hi))
    for lo,hi in((0,.1),(.1,.25),(.25,.5),(.5,1.01)): row(f'charge ratio {lo}-{hi}',b.r.between(lo,hi),p.r.between(lo,hi))
    for lo,hi in((0,30),(30,60),(60,100),(100,200),(200,900)): row(f'|dt0| {lo}-{hi}',b.dt.between(lo,hi),p.dt.between(lo,hi))
    q=lambda s:np.nanpercentile(s,[10,50,90]).round(0); print('  weak-track charge data',q(np.minimum(b.q_total1,b.q_total2)),'sim',q(p.q2),'strong',q(np.maximum(b.q_total1,b.q_total2)),q(p.q1))
