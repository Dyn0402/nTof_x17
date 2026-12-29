"""kindcheck.py -- fu_digi.py of pairs2 split by event kind (lone = one electron, the natural case; near / xray / pair = events with more in the gap) and by candidate choice (nearest candidate of any quality, as fu_digi; or a two-view track that passes the data's cuts). Angle error against the true direction in the first 1.5 mm of the gap. -> kindcheck.csv"""
import numpy as np,pandas as pd,glob,json; Q='/media/ucla/work/ntof_pass2/holistic2/geant/dig/'; O=[]
src=open('/media/ucla/work/ntof_pass2/holistic4/pairs2/fu_digi.py').read(); ns={}; exec(src[:src.index("for kind in ('e','mu')")],ns); truth=ns['truth']
src=open('ana12.py').read(); i=src.index('def tr('); j=src.index('T=[(r.event'); exec(src[i:j])
for a in 'AC':
    sel=pd.read_parquet(Q+f'sel_{a}.parquet').set_index('key'); g=pd.concat([pd.read_parquet(f) for f in glob.glob(Q+f'out/{a}_*.parquet')]); x=pd.read_parquet(Q+f'steps_{a}.parquet',filters=[('key','in',list(g.key))]); t=truth(x).set_index('key'); M=[]
    for r in g[g.key.isin(t.index)].itertuples():
        q=t.loc[r.key]; c=json.loads(r.cand) if isinstance(r.cand,str) else []
        def row(X,Y,m): M.append(dict(kind=r.kind,how=m,dx=199.4-X['p0']-q.u0,dy=Y['p0']-199.4-q.v0,ex=X['tan_theta']-q.eu,ey=-Y['tan_theta']-q.ev,tu=q.eu,tv=q.ev))
        cx=[z for z in c if z['plane']=='x']; cy=[z for z in c if z['plane']=='y']
        if cx and cy: row(min(cx,key=lambda z:abs(199.4-z['p0']-q.u0)),min(cy,key=lambda z:abs(z['p0']-199.4-q.v0)),'nearest candidate')
        k=[p for p in tr(r.cand) if ok(*p)]
        if k: row(*min(k,key=lambda p:abs(199.4-p[0]['p0']-q.u0)+abs(p[1]['p0']-199.4-q.v0)),'good track')
    M=pd.DataFrame(M); M=M[(M.dx.abs()<8)&(M.dy.abs()<8)]
    if abs(M.ex.median())>.05: print('sign?')
    for (h,k),z in list(M.groupby(['how','kind']))+[((h,'all'),z) for h,z in M.groupby('how')]:
        s=lambda v,p=68:1e3*np.percentile(abs(v-v.median()),p); O.append(dict(arm=a,how=h,kind=k,n=len(z),s68x=s(z.ex),s68y=s(z.ey),s95x=s(z.ex,95),s95y=s(z.ey,95),corr=np.corrcoef(z.ex,z.tu)[0,1]))
O=pd.DataFrame(O); O.to_csv('kindcheck.csv',index=False); print(O.round(2).to_string())
