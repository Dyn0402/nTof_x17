"""gain.py -- gain of the plastics against time from the 2.2 MeV hydrogen edge, runs >= 84, 36 sub-runs of the n_TOF pulse lists.  Spectrum(t) = a x reference(12-20 ms) at gain g + b x exp-like smooth part (two terms).  -> gain.csv"""
import glob,numpy as np,pandas as pd; P='../../holistic/trigger/pulses/'; T=[2,3,5,8,12,16,20,27]; BAR={(4,1):('A1',62,112),(4,2):('A2',62,112),(6,1):('C1',95,175),(6,2):('C2',95,165)}; W=1.; B=np.arange(30,400,W); H={}
for f in sorted(glob.glob(P+'*.parquet')):
    if 'bunches' in f or int(f.split('run_')[1].split('_')[0])<84: continue
    d=pd.read_parquet(f); q=pd.read_parquet(f[:-8]+'.bunches.parquet').set_index('bunch').intensity_e10; d=d[d.det.isin([4,6])]; d['ded']=(d.bunch.map(q)>=600).to_numpy(); run=int(f.split('run_')[1].split('_')[0]); t=d.t_ns.to_numpy()/1e6; j=np.digitize(t,T)-1
    for (i,c),(b,_,_) in BAR.items():
        for de in (0,1):
            m=((d.det==i)&(d.detn==c)&(d.ded==bool(de))).to_numpy()&(j>=0)&(j<len(T)-1); H[b,de]=H.get((b,de),0)+np.histogram2d(j[m],d.mV.to_numpy()[m],[np.arange(len(T)),B])[0]
O=[]; x=(B[1:]+B[:-1])/2; from scipy.ndimage import gaussian_filter1d as sm
for (b,de),h in H.items():
    lo,hi=[v[1:] for v in BAR.values() if v[0]==b][0]; ref=h[4]+h[5]; R=sm(ref,2.); u=(x>lo)&(x<hi); m=(lo+hi)/2
    for k in range(len(T)-1):
        y=h[k]; res=[]
        for g in np.linspace(.95,1.05,201):
            t=np.interp(x/g,x,R); M=np.c_[t,np.ones(len(x)),(x-m)/50,((x-m)/50)**2][u]; v=y[u]+(y.sum()/ref.sum())**2*ref[u]/3+1; A=M/v[:,None]**.5; Y=y[u]/v**.5; p,*_=np.linalg.lstsq(A,Y,rcond=None); res.append(((Y-A@p)**2).sum())
        res=np.array(res); G=np.linspace(.95,1.05,201); i=int(np.clip(res.argmin(),12,188)); pf=np.polyfit(G[i-12:i+13]-G[i],res[i-12:i+13],2); O.append(dict(bar=b,ded=de,lo=T[k],hi=T[k+1],g=G[i]-pf[1]/2/pf[0],eg=pf[0]**-.5*max(1,(res.min()/(u.sum()-5))**.5),chi2=res.min(),ndf=u.sum()-5))
O=pd.DataFrame(O); O.to_csv('gain.csv',index=False); O['s']=[f'{a:.4f}+-{e:.4f} ({c/n:.1f})' for a,e,c,n in zip(O.g,O.eg,O.chi2,O.ndf)]; print(O.pivot(index=['lo','hi'],columns=['bar','ded'],values='s').to_string())
for (lo,hi),z in O.groupby(['lo','hi']): w=1/z.eg**2; m=(z.g*w).sum()/w.sum(); print(lo,hi,'mean %.4f +- %.4f chi2 %.1f/7'%(m,w.sum()**-.5,(((z.g-m)/z.eg)**2).sum()))
