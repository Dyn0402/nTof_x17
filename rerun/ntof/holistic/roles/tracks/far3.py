"""far3.py -- are the non-capsule tracks going inward?  Compare near (|s| < 30 mm) and far (|s| > 60 mm) tracks at >= 30 ms, matched in the crossing point on the liquid/plastic: liquid fired, plastic energy, wall amplitude; and beam-off cosmics."""
import numpy as np,pandas as pd
M=pd.read_parquet('../dedx/trkscint.parquet',columns=['tag','event_id','arm','track_id','x_local','y_local','tanx','tany','ms','n_trk','cosmic','wmax','wg','Epl','E1','E2','bar','q_total','run']); print(M.ms.describe(),M.cosmic.sum())
G=pd.read_parquet('cache/trg.parquet',columns=['tag','eventId','liq_A','liq_C','ms']).rename(columns={'eventId':'event_id','ms':'tms'}); G=G[G.tms>=25]; M=M.merge(G,on=['tag','event_id'],how='inner'); M=M[(M.tms>=30)&(M.n_trk==1)]
XZ=(-10.9,-4.5)
for a in 'AC':
    m=M[M.arm==a].copy(); su=1 if a=='A' else -1; pin=-16.35 if a=='A' else 17.3
    # signed miss: line position at the axis plane minus late-band centre
    s=m.x_local-m.tanx*239.6; nr=np.median(s); m['s']=s-nr
    d=208+10-35.1; m['up']=m.x_local+m.tanx*d; m['vp']=m.y_local+m.tany*d; dl=275-35.1; m['ul']=m.x_local+m.tanx*dl; m['vl']=m.y_local+m.tany*dl
    m=m[(m.up.abs()<170)&(m.vp.abs()<120)&(m.up.abs()>10)&(m.ul.abs()<190)&(m.vl.abs()<190)&(m.Epl>0)]
    m['L']=m['liq_'+a].fillna(False).astype(bool); near=m[m.s.abs()<30]; far=m[m.s.abs()>60]; print(a,'offset',round(nr,1),'near',len(near),'far',len(far))
    # weight near to the far sample in (up,vp) and path
    e=np.arange(-170,171,34); f=np.arange(-120,121,40); H=lambda z:np.histogram2d(z.up,z.vp,[e,f])[0]; w=(H(far)/len(far))/np.maximum(H(near)/len(near),1e-9); iw=w[np.clip(np.digitize(near.up,e)-1,0,len(e)-2),np.clip(np.digitize(near.vp,f)-1,0,len(f)-2)]
    r=lambda x,w:(np.average(x,weights=w)); ln,lf=r(near.L,iw),far.L.mean(); print(f'  liquid fired: near {ln:.3f}, far {lf:.3f} +- {(lf*(1-lf)/len(far))**.5:.3f}')
    b=[0,2,3,4,5,6,7,9,12,30]; hn=np.histogram(near.Epl,b,weights=iw)[0]/iw.sum(); hf=np.histogram(far.Epl,b)[0]/len(far); print('  plastic MeV bins',b,'\n   near',hn.round(3),'\n   far ',hf.round(3),'\n   ratio',(hf/hn).round(2))
    for lo,hi in ((3,4),(4,5),(5,6),(6,8),(8,20)):
        k=near.Epl.between(lo,hi); q=far.Epl.between(lo,hi); print(f'   E {lo}-{hi}: liquid near {np.average(near.L[k],weights=iw[k.to_numpy()]):.3f} far {far.L[q].mean():.3f} n {q.sum()}')
    print('  wall mV q16/50/84 near',near.wmax.quantile([.16,.5,.84]).round(0).tolist(),'far',far.wmax.quantile([.16,.5,.84]).round(0).tolist(),' q_total/path near',(near.q_total/np.sqrt(1+near.tanx**2+near.tany**2)).quantile([.16,.5,.84]).round(0).tolist(),'far',(far.q_total/np.sqrt(1+far.tanx**2+far.tany**2)).quantile([.16,.5,.84]).round(0).tolist())
    for n,z in (('near',near),('far',far)): print('  bar predicted=hit',n,((z.up>0)==(z.bar==(1 if False else 2))).mean().round(3), 'x sign corr')
