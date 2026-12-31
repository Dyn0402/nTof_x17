"""m3: per element, hard pulses with and without the capture reweighting, old and new"""
import numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as sc
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; H='/media/ucla/work/ntof_pass2/'; W=pd.read_csv(H+'holistic3/xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
print(W.loc[[1,13,14,17,20,24,26,28,29]].iloc[:,4:16].round(2).to_string()); r=np.random.default_rng(1); G='DBAC'
def el(f,per):
    x=np.load(C+f); O=[]
    t=x['t']/1e6+72.2985e-3*19.5/np.sqrt(x['E0'])*(19.66/19.5-1); win=(t>1.008)&(t<20)&(x['kind']!=3)
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(win&(x['arm']==a)&(x['p'][:,b]>2)); e=x['p'][q,b].astype(float); n=G[a]+str(b+1)
            for _ in range(4): E=sc.plastic_MeV(sc.smear_mV(e,n,r,period=per),n,period=per)[0]; h=(E>3)&(E<7); O.append(pd.DataFrame(dict(Z=x['Z'][q][h],k=x['kind'][q][h],reg=x['reg'][q][h],e=e[h],w=x['w'][q][h]/4,l=np.where(x['kind'][q][h]==1,LU[x['Z'][q][h],np.minimum((e[h]*2).astype(int),23)],1.))))
    return pd.concat(O)
for a,b,per in(('old_none_368','new_none_171','none'),('old_3He_219','new_3He_141','pre'),('old_E_none_40','new_E_none_42','none')):
    S={}
    for lab,f in(('old',a),('new',b)):
        d=el(f+'.npz',per); d['wl']=d.w*d.l; g=d.groupby('Z').agg(raw=('w','sum'),lu=('wl','sum'),n=('w','size')); g['LU']=g.lu/g.raw; S[lab]=g
    t=S['old'].join(S['new'],lsuffix='_old',rsuffix='_new',how='outer'); print(a,b); print(t.sort_values('lu_new',ascending=False).head(11).round(2).to_string())
