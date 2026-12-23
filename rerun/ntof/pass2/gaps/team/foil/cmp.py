"""cmp.py -- bench and n_TOF maps of T side by side in 50 mm cells (view-mean), local gaps g = g0 (T/T0)^(1/(1+b)), b=0.6 (measured dlnv/dlnT=-0.37), g0 and T0 from the line sample; figure bench_ntof.png"""
from fl import *; import bmap,map2; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=np.arange(-200,201,50.); rng=np.random.default_rng(3); a=1-.37
def cells(D,G,minn=25,boot=8):
    T=np.full((8,8),np.nan); Te=T.copy(); N=np.zeros((8,8)); i,j=np.digitize(D['v'],F)-1,np.digitize(D['u'],F)-1
    for y in range(8):
        for x in range(8):
            k=np.flatnonzero((i==y)&(j==x)); N[y,x]=len(k)
            if len(k)<minn: continue
            f=lambda q: np.array([G.fit(np.median(D[p][q],0))[1] for p in 'XY'])
            t=f(k)
            if abs(t[0]-t[1])>120 or not 450<t.mean()<1450: continue
            T[y,x]=t.mean(); Te[y,x]=np.std([f(rng.choice(k,len(k))).mean() for _ in range(boot)])
    return T,Te,N
B=bmap.B; res={}; show=lambda M,f='%7.1f':print('\n'.join(' '.join('      .' if not np.isfinite(q) else f%q for q in r) for r in M[::-1]))
GB={'A':{'long_run_resist_490V_drift_1000V':28.7},'C':{'long_run':28.6,'resist_det6_435V_det7_435V_drift_700V':28.8,'resist_det6_445V_det7_445V_drift_700V':28.1},'D':{'long_run':30.0,'resist_det6_435V_det7_435V_drift_700V':28.9,'resist_det6_445V_det7_445V_drift_700V':29.4}}
GN={'A':28.0,'C':28.6,'D':26.1}; TN={'A':704.5,'C':934.,'D':855.}
import pandas as pd; CB=pd.read_csv(R/'rerun/ntof/pass2/gaps/results/gap_bench.csv').groupby(['arm','row']).T_box.mean()
fig,ax=plt.subplots(2,3,figsize=(15,9))
for c,arm in enumerate('ACD'):
    d=map2.ev(arm); T,Te,N=cells(d,fitter(arm),60); gn=GN[arm]*(T/TN[arm])**a
    num=0;den=0; per=[]
    for row,g0 in GB[arm].items():
        q,_=bmap.ev(B/row/f"mx17_{ {'A':3,'C':6,'D':7}[arm]}"/'col.npz'); t,te,n=cells(q,fitter(arm,q['X'].shape[1]),25); g=g0*(t/CB[arm,row])**a; e=g*a*te/t+1e-3
        w=np.where(np.isfinite(g),1/e**2,0); num=num+np.nan_to_num(g)*w; den=den+w; per.append(g)
    gb=np.where(den>0,num/np.maximum(den,1e-9),np.nan); ge=np.where(den>0,1/np.sqrt(np.maximum(den,1e-9)),np.nan)
    print(f'=== {arm} n_TOF gap (mm)'); show(gn); print('bench gap'); show(gb); print('bench err'); show(ge); print('difference n_TOF - bench'); show(gn-gb)
    k=np.isfinite(gn)&np.isfinite(gb); print(arm,'common cells',k.sum(),'mean n_TOF %.2f bench %.2f'%(gn[k].mean(),gb[k].mean()),'diff mean %.2f rms %.2f'%((gn-gb)[k].mean(),(gn-gb)[k].std()),'map corr %.2f'%np.corrcoef(gn[k],gb[k])[0,1],'n_TOF all cells mean %.2f'%np.nanmean(gn))
    if arm!='A':
        a0,a1=per[0],np.nanmean(per[1:],0); s=np.isfinite(a0)&np.isfinite(a1); print('bench long run vs the HV runs: mean diff %.2f rms %.2f corr %.2f'%((a0-a1)[s].mean(),(a0-a1)[s].std(),np.corrcoef(a0[s],a1[s])[0,1]))
    for r,(M,l) in enumerate(((gb,'bench'),(gn,'n_TOF'))):
        m=ax[r,c].pcolormesh(F,F,M,vmin=23,vmax=34,cmap='viridis'); ax[r,c].set_title(f'{arm} {l}: local gap (mm)'); ax[r,c].set_aspect('equal'); fig.colorbar(m,ax=ax[r,c])
    res.update({f'{arm}_n':gn,f'{arm}_b':gb})
fig.tight_layout(); fig.savefig(H/'bench_ntof.png',dpi=65); np.savez(H/'cmp.npz',**res)
