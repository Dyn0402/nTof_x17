"""mk_tables.py -- writes the two new tables of the patch from gains.csv, curves.csv, trk12b.csv, edges_new.csv: plastic_tube.csv (tube law per period and bar) and edges_tube.csv (edges.csv with the plastic rows in the new MeV)"""
import resp as RP,pandas as pd,numpy as np; from ntof_calorimetry import scint_cal as S; from scipy.optimize import brentq; D='patch/b/ntof_calorimetry/scint_cal_tables/'; C=pd.read_csv('curves.csv'); O=[]
for per,(k,pa) in RP.PER.items():
    for b in RP.BARS:
        r=RP.S.loc[b]; c=C[(C.per==per)&(C.bar==b)]; O.append(dict(period=per,bar=b,k=RP.G[k][b],R=r.R if pa!='T' else 1.,R_err=max(abs(r.R/RP.RDIR[b]-1),.02) if pa!='T' else 0.,check={'none':'none (k from the 2.223 MeV line itself)','pre':'2.223 MeV line','jul17':'2.223 MeV line, two routes','jul18':'2.223 MeV line, two routes','jul19':'2.223 MeV line, two routes','prod':'2.223 MeV line, 12B, sources','beamoff':'cosmic muons, sources'}[per],s=r.s*(RP.V12[per][b]/1400)**r.beta,p=r.p,q=r.q,a=RP.ab(b)[0],b=RP.ab(b)[1],**{f'err_{e:g}':x for e,x in zip(c.E,c.err)}))
pd.DataFrame(O).round(6).to_csv(D+'plastic_tube.csv',index=False)
E=S.ED.reset_index().copy(); N=pd.read_csv('edges_new.csv').set_index('bar'); LE=1.012; me=.511; ce=lambda g:g*2*g/me/(1+2*g/me); rng=np.random.default_rng(1); z=rng.normal(size=40000)
for i,b in enumerate(E.ch[:8]):
    r=N.loc[b]; f=lambda e:(RP.mV(S._pearson(np.full(len(z),e*LE),z,*RP.ab(b)),b)>r.edge_mV).mean(); E.loc[i,['edge_MeV_e','err','rel','edge_MeV_gamma_deposit','min_gamma_MeV','e10','e90']]=[r.edge_MeV_e,r.err,r.err/r.edge_MeV_e,r.gamma_dep,brentq(lambda g:ce(g)-r.gamma_dep,.1,9),brentq(lambda e:f(e)-.1,.5,8,xtol=1e-3),brentq(lambda e:f(e)-.9,.5,8,xtol=1e-3)]
E.to_csv(D+'edges_tube.csv',index=False); print(E.iloc[:8].round(3).to_string())
