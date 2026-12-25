"""t1.py -- data (>=25 ms, production runs >= 84) against digitised 12B: every track quantity; sim reweighted to the data in (|tanx|,|tany|).  Rank by KS distance, with the spread between runs as reference."""
import numpy as np,pandas as pd,simlib as S,matplotlib.pyplot as plt
Q=['x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_n_dropped','y_n_dropped','x_n_candidates','y_n_candidates','q_total','x_q_sum','y_q_sum','lnxy','qlen','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','duend','du50','x_t0','y_t0','dt0','chi2dof_x','chi2dof_y','x_n_sig5','y_n_sig5','fsig_x','fsig_y','seedfrac_x']
def der(d):
    d=d.copy(); p=np.sqrt(1+d.tanx**2+d.tany**2); d['qlen']=d.q_total/p; d['lnxy']=np.log(d.x_q_sum.clip(1)/d.y_q_sum.clip(1)); d['duend']=d.x_q_uend-d.y_q_uend; d['du50']=d.x_q_u50-d.y_q_u50; d['dt0']=d.x_t0-d.y_t0
    d['fsig_x']=d.x_n_sig5/d.x_n_strips; d['fsig_y']=d.y_n_sig5/d.y_n_strips; d['seedfrac_x']=d.x_n_seed/d.x_n_strips; return d
def ks(a,w,b,v):
    m=np.isfinite(a);a,w=a[m],w[m]; m=np.isfinite(b);b,v=b[m],v[m]; g=np.unique(np.concatenate([np.quantile(a,np.linspace(0,1,200)),np.quantile(b,np.linspace(0,1,200))]))
    c=lambda x,z:np.concatenate([[0],np.cumsum(z[np.argsort(x)])])[np.searchsorted(np.sort(x),g,side='right')]/z.sum(); return abs(c(a,w)-c(b,v)).max()
def wq(x,w,q): m=np.isfinite(x);x,w=x[m],w[m]; i=np.argsort(x); return np.interp(q,np.cumsum(w[i])/w.sum(),x[i])
if __name__=='__main__':
    rows=[]
    for a in 'AC':
        D=pd.read_parquet(f'cache/trk_{a}.parquet',filters=[('ms','>=',25),('run','>=',84),('cosmic','==',False),('gated','==',True)],columns=['run','ev','tag','tanx','tany','x_local','y_local','dca_source_mm']+[c for c in Q if c not in('lnxy','qlen','duend','du50','dt0','fsig_x','fsig_y','seedfrac_x')]); D=D[(D.x_t0<=300)&(D.y_t0<=300)]
        s=der(S.b12(a)); D=der(D); e=np.arange(0,.51,.1)
        hd=np.histogram2d(D.tanx.abs(),D.tany.abs(),[e,e])[0]/len(D); hs=np.histogram2d(s.tanx.abs(),s.tany.abs(),[e,e])[0]/len(s); ix=lambda d:(np.clip((d.tanx.abs()/.1).astype(int),0,4),np.clip((d.tany.abs()/.1).astype(int),0,4))
        w=np.minimum((hd/np.maximum(hs,1e-9))[ix(s)],5); neff=w.sum()**2/(w**2).sum(); one=np.ones(len(D)); print(a,'data',len(D),'sim',len(s),'neff',round(neff))
        R={r:g for r,g in D.groupby('run') if len(g)>5000}
        for q in Q:
            x=D[q].to_numpy(float); y=s[q].to_numpy(float); k=ks(x,one,y,w); rr=[ks(g[q].to_numpy(float),np.ones(len(g)),x,one) for g in R.values()]
            qd,qs=wq(x,one,[.16,.5,.84]),wq(y,w,[.16,.5,.84]); rows.append(dict(arm=a,q=q,ks=k,ks_stat95=1.36/neff**.5,ks_run_med=np.median(rr),ks_run_max=max(rr),d16=qd[0],d50=qd[1],d84=qd[2],s16=qs[0],s50=qs[1],s84=qs[2]))
    T=pd.DataFrame(rows).sort_values(['arm','ks'],ascending=[1,0]); T.to_csv('t1_rank.csv',index=False); pd.set_option('display.width',250); print(T.round(3).to_string(index=False))
