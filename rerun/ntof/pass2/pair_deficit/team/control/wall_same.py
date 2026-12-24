import glob,json,numpy as np,pandas as pd
rng=np.random.default_rng(3); EV=.3; NA=[(0,2),(0,3),(1,3)]; ADJ=[(0,1),(1,2),(2,3)]
S=json.load(open('/media/dylan/data/x17/calorimetry/wp/summary.json')); MV=S['wall_mv_per_mev']
C=json.load(open('/media/dylan/data/x17/calorimetry/c1/calib_plastic_e.json'))['bars']
rows=[]
def cnt(G,m): 
    b=G>=EV; na=np.zeros(len(b),bool); ad=na.copy()
    for i,j in NA: na|=b[:,i]&b[:,j]
    for i,j in ADJ: ad|=b[:,i]&b[:,j]
    return na&m,ad&m
D={a:[] for a in 'AC'}
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/stack_run_*.parquet')):
    t=pd.read_parquet(f,columns=['subrun','event_id','arm','t_since_flash_ns','hw_A','hw_C','n_trk','x_t0','y_t0']+[f'w{i}_amp_{o}' for i in range(1,9) for o in('on','off')])
    t=t[t.t_since_flash_ns>=25e6]; t['ok']=(t.x_t0<=300)&(t.y_t0<=300)
    for a in 'AC':
        q=t[(t.arm==a)&(t[f'hw_{a}'].astype(bool))]; q=q.assign(n=q.groupby(['subrun','event_id']).arm.transform('size')).drop_duplicates(['subrun','event_id'])
        o={}
        for w in('on','off'):
            G=np.stack([np.nan_to_num(q[f'w{2*g+1}_amp_{w}'].to_numpy(float))+np.nan_to_num(q[f'w{2*g+2}_amp_{w}'].to_numpy(float)) for g in range(4)],1)/MV[a]; o[w]=G
        on,adj=cnt(o['on'],True); 
        off=((o['on']>=EV).any(1))&np.any([(o['on'][:,i]>=EV)&(o['off'][:,j]>=EV)|(o['on'][:,j]>=EV)&(o['off'][:,i]>=EV) for i,j in NA],axis=0)
        D[a].append(pd.DataFrame(dict(n=q.n.to_numpy(),na=on,adj=adj,off=off)))
P=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/media/dylan/data/x17/calorimetry/wp_g4/parts/*.parquet'))])
uc=-250+25*(np.arange(20)+.5); gi=np.digitize(uc,[-225,-125,-25,75,175])-1
for a,s in(('A',2),('C',3)):
    d=pd.concat(D[a]); n=len(d); k=d.na.sum(); off=d.off.sum(); two=d.n>=2
    print(f'DATA {a}: events {n}, non-adjacent double {100*k/n:.3f} % (off-time {100*off/n:.3f}), adjacent {100*d.adj.mean():.3f}; P(>=2 trk|NA) {two[d.na].mean():.3f}; P(NA|>=2 trk) {d.na[two].mean():.3f}; >=2 trk {100*two.mean():.3f} %')
    x=P[(P.arm==s)&(P.lead_w_span>=20)]
    # lead acceptance
    if True:
        W=x[[f'w{c:02d}' for c in range(20)]].to_numpy(float); G=np.stack([W[:,gi==g].sum(1) for g in range(4)],1); G=np.clip(G+rng.normal(size=G.shape)*.08*np.sqrt(np.clip(G,0,None)*.462),0,None)
        pl=[]
        thr=dict(A=(2.88,2.59),C=(2.20,2.11))[a]
        for c,h in zip(('pL','pR'),thr): e=x[c].to_numpy(float); pl.append(np.clip(e+rng.normal(size=len(e))*.2*np.sqrt(np.clip(e,0,None)*3.4),0,None)>=h)
        tr=(pl[0]|pl[1])&(G.max(1)>=.29)
        na,ad=cnt(G,tr); m=tr.sum(); n2=(x.n_lep>=2).to_numpy()
        print(f'G4   {a}: events {m}, non-adjacent double {100*na.sum()/m:.3f}+-{100*na.sum()**.5/m:.3f} % (k {na.sum()}), adjacent {100*ad.sum()/m:.3f}; n_lep>=2 (>=3 steps) in {n2[na].mean():.2f} of them; of n_lep==1 only: {100*(na&~n2).sum()/(tr&~n2).sum():.3f}')
