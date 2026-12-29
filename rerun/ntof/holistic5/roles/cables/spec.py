"""spec.py -- share of chlorine allowed by the measured early spectrum when the rest of the missing part is iron, copper, or an Fe/Al mix -> spec.csv. Uses photons' elfit.py (read only)."""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H+'/../../holistic4/photons'); sys.path.insert(0,'.'); sys.dont_write_bytecode=True
import elfit as F,numpy as np,pandas as pd
hd=(F.EB[:-1]>=3)&(F.EB[:-1]<7); T0=F.tmpl; n=lambda t:t/t[hd].sum(); O=[]; MIX=dict(Fe=dict(Fe=1),FeAl=dict(Fe=.7,Al=.3),Al=dict(Al=1),Ni=dict(Ni=1))
for nm,rest in MIX.items():
    for em in(3.,1.):
        for gain in(True,False):
            for f in np.arange(0,1.01,.1):
                F.tmpl=lambda e,r='iso',d=False:f*n(T0('Cl',r,d))+(1-f)*sum(w*n(T0(k,r,d)) for k,w in rest.items())
                c,nd,par,A=F.fit('x',tail=True,emin=em,gain=gain); O.append(dict(rest=nm,emin=em,gain_free=gain,share_Cl=round(f,1),chi2=c,ndf=nd,gain=100*par[0]))
O=pd.DataFrame(O); O.to_csv(H+'/spec.csv',index=False); print(O.pivot(index='share_Cl',columns=['rest','emin','gain_free'],values='chi2').round(0).to_string())
