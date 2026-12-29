"""hand.py -- sizes of other sources, by element from Geant4 and by hand; 66Cu with the completed source list"""
import io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    from a28 import *
t=pd.read_parquet('../chain/tal_nph.parquet'); c=t[(t.kind==1)&t.tb.between(25,35)].groupby('Z').nw.sum(); P=pd.read_parquet('../chain/prompt_nph.parquet'); P=P[(P.kind==1)&(P.st/1e6).between(1.008,19.95)]; h=(((P[['p0','p1']]>3)&(P[['p0','p1']]<7)).sum(1)*P.w).groupby(P.Z).sum(); n=P.groupby('Z').size()
q=pd.DataFrame(dict(captures=c,hard=h)).fillna(0); q['factor_needed_for_698']=1+698/q.hard.replace(0,np.nan); print(q.sort_values('hard',ascending=False).head(16).round(1).to_string())
g=pd.read_parquet('../chain/dec_nph.parquet'); print('clusters 56Mn >.6',((g.A==56)&(g[['p0','p1']].max(axis=1)>.6)).sum())
print('Mn captures all times',t[(t.kind==1)&(t.Z==25)].nw.sum(),'41Ar made',t[(t.kind==4)&(t.Z==18)&(t.A==41)].nw.sum())
print('by hand: 41Ar atoms 71/pulse, .16 Hz in plastics -> in 19 ms: %.4f pulses, none above 3 MeV'%(.16*.019)); print('steady 3-7 MeV level per 19 ms: subtracted .05/ms -> %.1f'%(.05*19))
CU=5.12*60/ll; I['Cu']=idx(CU)/CU
y=Y(.6,4.5)
for mg in('free',18,0):
    cc=('Li','N','Al','Cu','Mn')+(('Mg',) if mg=='free' else ()); yy=y[ok]-(0 if mg=='free' else mg*I['Mg'][ok]*LIVE)-80*I['Na'][ok]*LIVE; p,e,d=fit(yy,np.stack([I[x] for x in cc],1)[ok],one[ok]); print('66Cu >.6 MeV, 27Mg',mg,': %.0f +- %.0f, 28Al %.0f, Mn %.0f, dev %.1f'%(p[3],e[3],p[2],p[4],d))
