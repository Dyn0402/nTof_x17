"""total2.py -- data / Geant4 for the three targets with own factors by element, near (complete cascades, < 1.3 m) and far (single photons), fan2.csv; factor of an element used if its relative error is below 30 %, else the mean of its place ('place' = one mean factor for near and one for far). B4C and the beam edge: share of near captures per (place, element) from the 3He and empty runs. Errors: factors by bootstrap value, raw counts by events, data 3 % (energy scale etc. as in gamma10 not repeated). -> total2.csv"""
import numpy as np,pandas as pd; from fan import hard,PL,B
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; F=pd.read_csv('fan2.csv').set_index(['place','Z']); r=np.random.default_rng(8); FN={'none':'new_none_171','B4C':'new_B4C_224','3He':'new_3He_141','E_none':'new_E_none_42','E_3He':'new_E_3He_24'}; DATA=dict(none=273.68,B4C=399.86,**{'3He':1210.74}); G10=dict(none=147.4,B4C=191.2,**{'3He':462.8}); H={}
for k,f in FN.items():
    x=np.load(C+f+'.npz'); t=x['t']/1e6; m=(t>1.008)&(t<20)&(x['kind']!=3); i=hard(x['p'][m,0],x['p'][m,1],x['arm'][m],'pre' if k in('B4C','3He','E_3He') else 'none',r,6); H[k]=pd.DataFrame(dict(Z=x['Z'][m][i],pl=PL(x['reg'][m][i]),w=x['w'][m][i]/6)).groupby(['pl','Z']).w.sum().reset_index()
R=pd.concat([pd.read_parquet(B+f'room_{t}.parquet') for t in('3he','none')]); k=hard(R.p0.to_numpy(),R.p1.to_numpy(),R.arm.to_numpy(),'pre',r,6); R=R.iloc[k]; R['near']=(np.sqrt(R.x**2+R.y**2+R.z**2)<1300)*1.; R['pl']=PL(R.reg.to_numpy()); R['wn']=R.w*R.near; s=R.groupby(['pl','Z'])[['w','wn']].sum(); sh=(s.wn/s.w); sp=R.groupby('pl').wn.sum()/R.groupby('pl').w.sum()
q=F[~F.index.get_level_values('Z').isin([1,13])]; mean={p:(q.loc[p].M.sum()/q.loc[p].G.sum()) for p in('near','far')}; print('mean factors',mean)
def fac(p,z,mode,rn=None):
    n=sh.get((p,z),sp[p]); o=0
    if z in(0,1,13): return 1.
    for pl,v in(('near',n),('far',1-n)):
        f,e=(F.f.get((pl,z),np.nan),F.e.get((pl,z),np.nan)); u=mode=='element' and np.isfinite(f) and np.isfinite(e) and 0<e<.3*f; o+=v*((f if rn is None else f+e*rn[(pl,z)]) if u else mean[pl]*(1 if rn is None else 1+(.045 if pl=='near' else .085)*rn[(pl,0)]))
    return o
O=[]
for p,d in DATA.items():
    x=pd.concat([H[p],H['E_3He' if p=='3He' else 'E_none']]); a={m:sum(w*fac(b,z,m) for b,z,w in x[['pl','Z','w']].itertuples(index=False)) for m in('element','place')}; T=[]
    for _ in range(200): rn={(b,z):r.normal() for b in('near','far') for z in range(100)}; T.append(sum(w*fac(b,z,'element',rn) for b,z,w in x[['pl','Z','w']].itertuples(index=False)))
    O.append(dict(target=p,data=d,raw=x.w.sum(),gamma10=G10[p],own=a['element'],e_factors=np.std(T),own_mean=a['place'],r_g10=d/G10[p],r_own=d/a['element'],r_mean=d/a['place'],move=a['element']/G10[p]-1))
O=pd.DataFrame(O); O.to_csv('total2.csv',index=False); print(O.round(3).to_string())
