"""share.py -- one value for the outside share: inner counters from three constraints, places wall+chamber, runs without target -> share.csv"""
import numpy as np,pandas as pd
R=pd.DataFrame([('far tracks',.093,.014),('pairs of arms',.101,.014),('P(wall), +-40 ns',.127,.011)],columns=['inner','v','e'])   # .014 = 15 % Geant4 classes (assumed by role far); .101 = mean of opposite .102 and adjacent .099
c=.012; e1=np.hypot(((.014**2+.014**2)/4-c**2/2*0)**.5*1.2,0); t=.097; et=.012       # tracks and pairs share the class error: mean .097 +- .012
w=np.array([1/et**2,1/.011**2]); m=(w*[t,.127]).sum()/w.sum(); x2=(w*(np.array([t,.127])-m)**2).sum(); e=w.sum()**-.5*max(1,x2**.5); print('inner %.3f +- %.3f, chi2 %.1f/1'%(m,e,x2))
wc,ewc=.053,.013; T,eT=m+wc,np.hypot(e,ewc); N,eN=.203,.025; W=np.array([1/eT**2,1/eN**2]); M=(W*[T,N]).sum()/W.sum(); print('total %.3f +- %.3f; none %.3f +- %.3f; mean %.3f +- %.3f chi2 %.1f/1'%(T,eT,N,eN,M,W.sum()**-.5,(W*(np.array([T,N])-M)**2).sum()))
S=.18; ds=.02; dec=lambda s:747+(652-747)*(s-.15)/.11; B=lambda s:.97+(.84-.97)*(s-.15)/.11; print('decays (drawn) at .18:',dec(S),'+-',747/.85*ds,' B2 ratio',B(S),' with wall efficiency .976:',B(S)/.976); print('old flat mean',dec(.205),B(.205))
pd.DataFrame([dict(inner=m,e_inner=e,total=T,e_total=eT,none=N,e_none=eN,adopted=S,e_adopted=ds,decays=dec(S),ratio_B2=B(S))]).to_csv('share.csv',index=False)
