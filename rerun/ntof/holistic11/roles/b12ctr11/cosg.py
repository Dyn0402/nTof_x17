"""cosg.py -- gain of the no-target runs above 13 MeV from cosmic muons: rate of pulses above E0 in 10-19.9 ms against beam-off; g = factor on the energy that makes the rates equal. -> cosg.csv"""
from lib11 import *; C,Lc=cosm(); R=[]
for s,per in(('none',None),('pre',None),('prod',None)):
    try: D,Q,nb,_=load(SETS[s])
    except Exception: continue
    t1,t2=(10,19.9) if s!='prod' else (60,79); live=nb*(t2-t1)*1e-3; d=D[(D.t>t1)&(D.t<t2)]
    for k in range(8):
        x=d.E[d.bar==k].to_numpy(); c=C.E[C.bar==k].to_numpy(); r=[]
        for E0 in(15,17,20):
            n=(x>E0).sum(); m=(c>E0).sum()*live/Lc; gs=np.arange(.6,1.5,.01); cn=np.array([(x*g>E0).sum() for g in gs]); ok=np.abs(cn-m)<np.sqrt(m); r+=[n/m,m**-.5,gs[np.abs(cn-m).argmin()],np.ptp(gs[ok])/2 if ok.any() else np.nan]
        R.append(dict(set=s,bar=BARS[k],**dict(zip([f'{a}{e}' for e in(15,17,20) for a in('ratio','er','g','eg')],r))))
R=pd.DataFrame(R); R.to_csv('cosg.csv',index=False); print(R.round(3).to_string())
