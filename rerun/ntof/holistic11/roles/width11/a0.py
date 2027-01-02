"""a0.py -- cache the smeared model of my samples (births v_mix, weights for any beam later) -> mod_{A,C,D}.parquet"""
from lib11 import *
F=sorted(f[:-15] for f in glob.glob(ME+'sim/*_tracks.parquet') if __import__('os').path.exists(f[:-15]+'_n.txt')); 
OLD=sorted(f[:-15] for f in glob.glob(W+'holistic8/refpoint/sim/*_tracks.parquet'))+[W+'holistic3/xs/nosheet/sim/B2_1']; NO=3e5*len(OLD); NM=4e5*len(F); t=tracks(OLD+F); print(len(OLD),'old and',len(F),'new samples, tracks',len(t))
X,Y,Z=geo._gr; PO=dict(P=np.array([10.9,7.])+geo.FAST[2],turn=False); AO=geo.att(X,Y,Z)*geo.dens(X,Z,**PO); NA=AO.mean(); print('old library / my density: mean x z y',[round(float(np.average(q,weights=AO)),2) for q in(X,Z,Y)])
v=pd.read_csv(W+'holistic3/xs/new/v_B2.csv'); print('  library',(v.iloc[:,1:].mean().to_numpy()-geo.C0).round(2),'rms',v.iloc[:,1:].std().round(2).tolist(),'mine',[round(float(np.sqrt(np.average((q-np.average(q,weights=AO))**2,weights=AO))),2) for q in(X,Y,Z)])
for a in 'ACD':
    rng=np.random.default_rng(21); q=model(t,a,rng,rep=3,L=LC[a]); n=len(q); mu=det()['mu']; L=(LC[a]-14.5)/1e3; i=np.clip(np.digitize(abs(q.ty),TB)-1,0,3)
    ry=np.array([gcore((lambda w:w-w.median())(mu['ry'+b][mu['ry'+b].abs()<80]),70.) for b in('A','C')]); ry=dict(A=ry[0],C=ry[1],D=np.sqrt((ry**2).mean()))[a]
    q['yt']=q.y-LC[a]*q.ty+L*np.hypot(ry,17.3/q.pb)*rng.normal(size=n)+35; q['att']=geo.att(q.bx,q.by,q.bz); q['pr']=(NM*geo.prop(q.bx,q.bz)+NO*q.att*geo.dens(q.bx,q.bz,**PO)/NA)/(NM+NO); s,r=geo.sr(q.bx,q.by,q.bz); q['bs'],q['br']=s,r
    for c in q.columns:
        if q[c].dtype=='float64': q[c]=q[c].astype('float32')
    q.to_parquet(f'mod_{a}.parquet'); print(a,n,q.id.nunique(),'y error mrad',round(ry,1),flush=True)
