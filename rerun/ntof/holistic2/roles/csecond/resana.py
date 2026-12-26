"""resana.py -- average fit residual / peak against strip distance and sample (aligned on t0), |tan|<0.15, unsaturated, by peak height; relative rms residual vs peak; -> resid_mean.csv"""
import numpy as np,pandas as pd,glob; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; np.set_printoptions(linewidth=220,precision=1,suppress=True); T=['260805_14H06_000','260801_15H16_006','260808_08H26_002']; out=[]
def load(a):
    P=[];D=[];R=[]
    for t in T: p=pd.read_parquet(O+f'res_{a}_{t}.parquet'); z=np.load(O+f'res_{a}_{t}.npz'); P.append(p.assign(tag=t)); D.append(z['D']); R.append(z['R'])
    return pd.concat(P,ignore_index=True),np.concatenate(D),np.concatenate(R)
def align(X,t0):
    o=np.full((len(X),17,16),np.nan,np.float32); s=np.floor(t0/60).astype(int)
    for i,k in enumerate(s):
        for j in range(16):
            if 0<=j+k<X.shape[2]: o[i,:,j]=X[i,:,j+k]
    return o
if __name__=='__main__':
    for a in 'AC':
        P,D,R=load(a)
        for p in 'xy':
            m0=(P.plane==p)&(P['sat']==0)&(P.peak>0); print(f'\n### {a} {p}: chi2/dof, and rms residual on core strips / peak [%], by peak')
            for lo,hi in ((0,150),(150,300),(300,600),(600,1000),(1000,1800),(1800,3500)):
                k=(m0&(P.peak>=lo)&(P.peak<hi)).to_numpy(); 
                if k.sum()<15: continue
                rr=np.sqrt(np.nanmean(R[k][:,5:12]**2,axis=(1,2)))/P.peak[k]; n=P.noise[k]/P.peak[k]; print(f'  peak {lo}-{hi}: n {k.sum()} chi2/dof {np.median(P.chi2[k]/P.dof[k]):.2f} rms/peak {100*np.median(rr):.2f} noise/peak {100*np.median(n):.2f}')
            for lo,hi in ((300,800),(800,3500)):
                k=(m0&(P.peak>=lo)&(P.peak<hi)&(abs(P.tan)<.15)).to_numpy(); 
                if k.sum()<10: continue
                Z=align(R[k]/P.peak.to_numpy()[k][:,None,None],P.t0.to_numpy()[k]); V=align(D[k]/P.peak.to_numpy()[k][:,None,None],P.t0.to_numpy()[k]); M=100*np.nanmean(Z,0); S=100*np.nanstd(Z,0); print(f'  {a}{p} peak {lo}-{hi} |tan|<.15 n={k.sum()}: mean residual [% of peak], rows strip -5..5, columns sample from t0; then mean data, then event-to-event std'); 
                print(M[3:14,:14]); print(100*np.nanmean(V,0)[3:14,:14]); print('std',S[3:14,:14]) if lo==800 else None
                for i in range(17): out+=[dict(arm=a,plane=p,peak_lo=lo,n=k.sum(),strip=i-8,sample=j,mean=M[i,j],std=S[i,j],data=100*np.nanmean(V,0)[i,j]) for j in range(16)]
    pd.DataFrame(out).to_csv(O+'resid_mean.csv',index=False)
