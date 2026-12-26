"""f17.py -- does the wrong-angle class explain the higher charge of far tracks (dedx F17)?  Median charge per path relative to near tracks, single tracks: all, the discriminating subset D, its two classes, and what is left when the wrong-angle class is removed statistically.  Bootstrap errors. -> f17.csv"""
import numpy as np,pandas as pd; g=np.random.default_rng(1); R=[]
def med(x,B=200): x=np.asarray(x); return np.median(x),np.std([np.median(x[g.integers(0,len(x),len(x))]) for _ in range(B)])
for a,ed in (('A',(-116,-7,98)),('C',(-117,-6,101)),('D',(-116,-5,104))):
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&d.wboth&(d.ms<74)&(d.owmv<8)]; n=d[d.s.abs()<30]; c=np.polyfit(n.x_local,n.tanx,1); e=np.array(ed); o=np.array(n.assign(xw=n.x_local+92.4*n.tanx).groupby('wg').xw.median().sort_values().index); m=lambda x:np.min(np.abs(x.to_numpy()[:,None]-e),1); f=lambda x:o[np.digitize(x,e)]
    d['ch']=d.q_total/np.sqrt(1+d.tanx**2+d.tany**2); nm=d.ch[d.s.abs()<30].median(); d['ch']/=nm; xm,xc=d.x_local+92.4*d.tanx,d.x_local+92.4*np.polyval(c,d.x_local); d['gm'],d['gc']=f(xm),f(xc); d['D']=(d.gm!=d.gc)&(m(xm)>12)&(m(xc)>12)
    # near-track charge vs position: compare far tracks with near tracks at the same x_local,y_local cell
    d['cell']=(d.x_local//40).astype(int)*100+(d.y_local//40).astype(int); ref=d[d.s.abs()<30].groupby('cell').ch.agg(['median','size']); ref=ref['median'][ref['size']>200]; d['cp']=d.ch/d.cell.map(ref)
    for l,h in((60,100),(100,400)):
        q=d[d.s.abs().between(l,h)&d.cp.notna()]; D=q[q.D]
        for k,x in(('all',q),('subset',D),('measured group',D[D.wg==D.gm]),('capsule group',D[D.wg==D.gc])):
            r,er=med(x.ch); p,ep=med(x.cp); R.append(dict(arm=a,s=f'{l}-{h}',cls=k,n=len(x),raw=r,e_raw=er,same_place=p,e_same=ep))
R=pd.DataFrame(R); R.to_csv('f17.csv',index=False); print(R.round(3).to_string())
