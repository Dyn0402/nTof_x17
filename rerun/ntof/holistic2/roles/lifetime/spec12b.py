"""spec12b.py -- plastic spectrum of the late triggers (>= 40 ms) against the 12B simulation, and the end point it wants: the simulated decays are reweighted with the allowed shape p E (Q-T)^2 for other Q -> spec12b.csv, spec12b.npz
Fit per bar: norm, energy scale s (prior 1 +- ps), end point Q; 14 % of the triggers born in the plastic (role far) added with the calo sample at the true Q."""
import sys; import numpy as np,pandas as pd; CA='/media/ucla/work/ntof_pass2/holistic/calo/'
import os; os.chdir(CA); sys.path.insert(0,CA); sys.argv=['x']; from topo import simE,f,q,r_; os.chdir('/media/ucla/work/ntof_pass2/holistic2/lifetime'); from scipy.optimize import least_squares
from fit import data; d=data(); Q0=13.369; ARM='ABCD'
def sims(tag,seed): 
    c=os.getcwd(); os.chdir(CA); x,n=simE(tag,seed); os.chdir(c); return x,n
S=[]; ke=pd.read_parquet('beta_ke.parquet')
for s in range(4): x,n=sims('b12m',s+2); x=x[x.hw&(x.P>=2.8)].merge(ke,on=['job','event'],how='left'); S.append(x)
S=pd.concat(S); print('no beta energy',S.ke.isna().mean()); S=S[S.ke.notna()]; PL=pd.concat([sims('spl',s+2)[0] for s in range(4)]); PL=PL[PL.hw&(PL.P>=2.8)]
EE=d.EE; ie=np.arange(1,12); k=d.TE[:-1]>=40; bi=np.arange(8)
def w(Q): return np.where(S.ke<Q,(Q-S.ke)**2/np.maximum(Q0-S.ke,.02)**2,0)
def model(bar,s,Q,fp=.14):
    m=(S.arm.to_numpy()*2+S.bar.to_numpy()-1)==bar; h=np.histogram(S.P.to_numpy()[m]*s,EE,weights=w(Q)[m])[0]; p=(PL.bar.to_numpy()-1)==bar%2; g=np.histogram(PL.P.to_numpy()[p]*s,EE)[0].astype(float); return h/h[ie].sum()*(1-fp)+g/g[ie].sum()*fp
D=d.H[:,:,:,k][:,:,:,:,0].sum((0,3,4)); nb=(d.R.nb0+d.R.nb1).sum(); C=d.O.sum(0)/d.Toff*nb*(d.TE[1:][k][-1]-40)*1e-3; NET=D-C; VAR=D+C**2/np.maximum(d.O.sum(0),1)
if __name__=='__main__':
    rows=[]; QG=np.arange(11.5,15.51,.25); M={}
    for b in bi:
        y=NET[b][ie]; v=VAR[b][ie]+(.02*y)**2
        def chi(s,Q,ps): m=model(b,s,Q)[ie]; N=(y*m/v).sum()/(m*m/v).sum(); v2=v+(N*m)**2/2.5e3*0; return ((y-N*m)**2/v2).sum()+((s-1)/ps)**2,N
        ss=np.arange(.9,1.101,.01); X=np.array([[chi(s,Q,1e9)[0] for s in ss] for Q in QG]); M[b]=X
        for lab,ps in(('scale free',1e9),('scale +-5 %',.05),('scale fixed',1e-3)):
            Z=(X+((ss-1)/ps)**2).min(1); i=Z.argmin(); j=slice(max(i-3,0),i+4); p=np.polyfit(QG[j],Z[j],2); rows.append(dict(bar=ARM[b//2]+str(b%2+1),prior=lab,Q=-p[1]/2/p[0] if p[0]>0 else np.nan,eQ=p[0]**-.5*max(1,(Z.min()/8)**.5) if p[0]>0 else np.nan,s=ss[(X+((ss-1)/ps)**2)[i].argmin()],chi2=Z.min(),chi2_true=(X+((ss-1)/ps)**2)[abs(QG-13.25).argmin()].min(),n=D[b][ie].sum()))
    R=pd.DataFrame(rows); print(R.round(2).to_string()); R.to_csv('spec12b.csv',index=False)
    for l,g in R.groupby('prior'): g=g[g.Q.notna()]; W=1/g.eQ**2; print(l,'mean Q %.2f +- %.2f  chi2 %.1f/%d'%((g.Q*W).sum()/W.sum(),W.sum()**-.5,(((g.Q-(g.Q*W).sum()/W.sum())/g.eQ)**2).sum(),len(g)-1))
    np.savez('spec12b.npz',D=D,C=C,NET=NET,VAR=VAR,M=np.array([model(b,1.,Q0) for b in bi]),EE=EE)
