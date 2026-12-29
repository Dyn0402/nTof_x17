"""cosq.py -- cosmic muons (beam off run_149), wall x plastic: spectrum of the leading bar relative to A1+A2, no simulation. Curves of the table linearised with k at 4 MeV only. -> cosq.csv"""
from sl import *
k4={b:S.plastic_mV(4.,b)/4. for b in BARS}; S.P=NEW; k4={b:S.plastic_mV(4.,b)/4. for b in BARS}; T={b:dsel(b,wf=1.15)[1]/k4[b] for b in BARS}; print({b:len(t) for b,t in T.items()}); lo=3.5
print({b:round(EDG[b]/k4[b],2) for b in BARS}); ref=np.concatenate([T['A1'],T['A2']]); ed=[3.5,4,4.5,5,5.5,6,7,8,10,12,20,40]
qs=np.array([10,25,40,50,60,70,80,90,95]); R=[]
for b in BARS:
    x=T[b][T[b]>lo]; r=ref[ref>lo]; q=np.percentile(x,qs)/np.percentile(r,qs); g=np.random.default_rng(1); e=np.std([np.percentile(g.choice(x,len(x)),qs)/np.percentile(g.choice(r,len(r)),qs) for _ in range(100)],0); print(b,len(x),' '.join(f'{u:.3f}+-{v:.3f}' for u,v in zip(q,e))); R+=[dict(bar=b,q=u,E_ref=np.percentile(r,u),ratio=v,err=w) for u,v,w in zip(qs,q,e)]
print('E of ref',np.percentile(ref[ref>lo],qs).round(2)); pd.DataFrame(R).to_csv('cosq.csv',index=False)
print('fractions per band',ed)
for b in BARS: x=T[b][T[b]>lo]; h=np.histogram(x,ed)[0]; print(b,(h/len(x)).round(3))
