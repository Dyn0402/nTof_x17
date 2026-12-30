"""final.py -- the vector of earlytrk (final.csv, checked terms) with my bin errors and my position factor; p values -> final.csv"""
import numpy as np,pandas as pd; from scipy.stats import chi2
E=pd.read_csv('../earlytrk/final.csv'); OF=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/offcomp.csv'); L=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/live_fraction.csv'); L=L[L.runs=='82-162']; x=E.ratio.to_numpy(); N=len(E); live=[];alt=[]
for lo,hi in zip(E.lo,E.hi):
    b=OF[(OF.lo<=lo)&(OF.hi>=hi)].iloc[0] if not (OF.lo==lo).any() else OF[OF.lo==lo].iloc[0]; tot=E.ratio[E.lo==lo].iloc[0]+b.late/b.pred; r=0
    for c,wt in (('par',1. if hi<=8 else .4),('ded',0. if hi<=8 else .6)): z=L[(L.cls==c)&(L.lo_ms>=lo)&(L.hi_ms<=hi)]; r+=(wt*(z.rel_err**2).sum()**.5/len(z))**2; 
    live.append(np.hypot(r**.5,.007)*tot); alt.append(np.sqrt(r)*100)
print('live fraction error per bin, %',np.round(alt,2),'| times total/prediction with .7 % of the table',np.round(live,3),'earlytrk',E.live.round(3).tolist())
def test(sc,com,live,lab):
    V=np.diag(E.stat**2+np.asarray(live)**2)
    for c in ('eff','b12','leak'): V=V+np.outer(E[c],E[c])
    W=V/np.outer(x,x); z=np.log(x/sc); o=np.ones(N); c1=z@np.linalg.solve(W+com**2,z); Wi=np.linalg.inv(W); m=(o@Wi@z)/(o@Wi@o); c2=(z-m)@Wi@(z-m); e=np.hypot((o@Wi@o)**-.5,com); print('%-52s ratio %s mean %.2f +- %.2f (%.1f s) p(all 1) %.3f p(equal) %.3f'%(lab,np.round(x/sc,2),np.exp(m),np.exp(m)*e,m/e,chi2.sf(c1,N),chi2.sf(c2,N-1))); return dict(case=lab,scale=sc,mean=np.exp(m),err=np.exp(m)*e,sig=m/e,p1=chi2.sf(c1,N),peq=chi2.sf(c2,N-1),**{f'r{int(a)}':v for a,v in zip(E.lo,x/sc)})
O=[test(1,.201,E.live,'earlytrk as given'),test(1,.201,live,'earlytrk, my live error'),test(1,.201,[.007*t/.01 if 0 else l*.0+.0 for l,t in zip(live,live)],'earlytrk, no live error')]
for lab,R,ep in (('TURNED, 19.65 m, joint (t+r+x+y)',1.135*1.03,.15),('TURNED, tracks + yield only',1.252*1.03,.15),('TURNED, beam as 19.3 m, t+r+x',1.307*1.03,.15),('old map, 19.65 m, joint',.639,.21),('old map, beam as 19.3 m, t+r',.854,.21),('180 deg, 19.65 m, joint',.647,.21)): O.append(test(R,np.hypot(ep,.108),live,lab))
pd.DataFrame(O).round(3).to_csv('final.csv',index=False)
a=E.A/E.C; print('A/C',a.round(2).tolist(),'mean %.2f'%np.exp(np.log(a).mean()))
