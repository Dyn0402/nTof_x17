"""pfig.py -- arm mean of pcoin.csv -> pcoin_fig.csv, chi2 of data 3He against each source and against a capsule + plastics mixture"""
import pandas as pd,numpy as np
D='/media/ucla/work/ntof_pass2/holistic/early/'; P=pd.read_csv(D+'pcoin.csv'); R=[]
for s,q in P.groupby('src'): R.append(dict(src=s,n=len(q),**{f'P{i}':q[f'P{i}'].mean() for i in range(3)},**{f'e{i}':(q[f'e{i}']**2).sum()**.5/len(q) for i in range(3)}))
R=pd.DataFrame(R).set_index('src'); R.to_csv(D+'pcoin_fig.csv'); print(R[R.index.str.startswith(('data','h77'))].round(3).to_string()); PP=['P0','P1','P2']; EE=['e0','e1','e2']
for c in('data 3He','data B4C'):
    d=R.loc[c]
    for s in[x for x in R.index if x[:3]=='h77']: x=R.loc[s]; e=np.hypot((x[EE]).to_numpy(float),.08*d[PP].to_numpy(float)); print(c,s,'chi2/3 (8 %% syst) %.1f'%(((d[PP]-x[PP]).to_numpy(float)/e)**2).sum(),'mean ratio data/sim %.2f'%(d[PP].sum()/x[PP].sum()))
