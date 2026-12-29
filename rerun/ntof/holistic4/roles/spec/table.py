"""table.py -- tables for scint_cal: plastic_new.csv (bar, k, c, L0, a, b, mV and relative error at each energy) and wall_new.csv. Error = spread of even, odd, shape H and the curve without 12B (rms) plus 1.5 % common (gamma lines)."""
from sl import *; import rfit as F
rd=lambda n:pd.read_csv(f'resp_{n}.csv').set_index('bar'); K=rd('2_K'); al=[(rd('0_K'),'K'),(rd('1_K'),'K'),(rd('2_H'),'H'),(rd('9_K'),'K')]; E=[.5,1,1.5,2,2.5,3,3.5,4,5,6,7,8]; O=[]
for b in BARS:
    r=K.loc[b]; g=lambda e,q,s:float(F.f(e*S.LE,(q.k,q.c,q.L0),s)); O.append(dict(bar=b,k=r.k,c=r.c,L0=r.L0,a=r.a,b=r.b,edge_mV=EDG[b],edge_MeV_e=r.edge,**{f'mV_{e:g}':g(e,r,'K') for e in E},**{f'err_{e:g}':np.sqrt(np.mean([(g(e,q.loc[b],s)/g(e,r,'K')-1)**2 for q,s in al])+.015**2) for e in E}))
O=pd.DataFrame(O); O.to_csv('plastic_new.csv',index=False); print(O.set_index('bar')[[f'err_{e:g}' for e in E]].round(3).to_string()); print(O[['bar','edge_MeV_e']].round(2).T.to_string())
W=pd.read_csv('wallfit.csv').groupby('grp')[['scale','a','k_new']].mean(); W.to_csv('wall_new.csv'); from scipy.stats import spearmanr
HV=dict(A1=1237,A2=1177,B1=1440,B2=1248,C1=1214,C2=1312,D1=1331,D2=1448); FI=dict(A1=1.65,A2=1.56,B1=1.23,B2=1.60,C1=1.26,C2=1.53,D1=1.13,D2=1.33); cq=pd.read_csv('cosq.csv'); cq=cq[cq.q==70].set_index('bar').ratio; print('compression at 7.9 MeV against HV',spearmanr([cq[b] for b in BARS],[HV[b] for b in BARS]),'FIFO factor',spearmanr([cq[b] for b in BARS],[FI[b] for b in BARS])); print({b:(round(float(cq[b]),2),HV[b],FI[b]) for b in BARS})
