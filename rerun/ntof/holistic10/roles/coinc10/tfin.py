"""tfin.py -- off-capsule tracks, neighbour plastics > .5 MeV (and walls > .3): capture part of the data, explained part, missing part, against the elements -> tfin.csv. data = raw minus late part (its own share) ; unrelated tracks (share of a random hard trigger, .65)"""
import numpy as np,pandas as pd; d=pd.read_csv('tdata.csv'); r=pd.read_csv('../refcap10/data.csv'); r=r[(r.lo>=3)&(r.hi<=16)&(r.sel=='off')&(r.cl=='par')].groupby('arm')[['raw','un','late','cap']].sum(); R=3.2; eR=.6; O=[]
s=pd.read_csv('tsim.csv'); 
g=lambda w,o,k,th,rel,a:(lambda q:(q.share.iloc[0]/100,q.err.iloc[0]/100))(d[(d.win==w)&(d.off==o)&(d.kind==k)&(d.th==th)&(d.rel==rel)&(d.arm==a)])
for k,th,nm,un in(('P',.5,'plastics nb >.5',.0065),('W',.3,'walls nb >.3',.0062)):
    tot=0;W=0;V=0
    for a in 'AC':
        x,e=g(0,1,k,th,0,a); l,el=g(1,1,k,th,0,a); f=r.loc[a]; fl,fu=f.late/f.raw,f.un/f.raw; c=(x-fl*l-fu*un)/(1-fl-fu); ec=np.hypot(e,fl*el)/(1-fl-fu); print(nm,a,'raw %.2f+-%.2f late %.2f  fractions late %.3f unrelated %.3f -> captures %.2f+-%.2f'%(100*x,100*e,100*l,fl,fu,100*c,100*ec)); tot+=c*f.cap; W+=f.cap; V+=(ec*f.cap)**2
    c=tot/W; ec=V**.5/W; q=s[(s.src=='own mix near+mid')&(s.off==1)][nm].iloc[0]; ex,ee=[float(v)/100 for v in q.split(' ')[0].split('+-')]; rg=np.random.default_rng(1); F=1-1/np.clip(R+eR*rg.normal(size=4000),1.5,9); mm=(c+ec*rg.normal(size=4000)-(1-F)*(ex+np.hypot(ee,.1*ex)*rg.normal(size=4000)))/F; print(nm,'data captures %.2f+-%.2f explained %.2f+-%.2f MISSING %.2f+-%.2f'%(100*c,100*ec,100*ex,100*ee,100*np.median(mm),100*mm.std())); O.append(dict(q=nm,data=100*c,e=100*ec,expl=100*ex,ee=100*ee,missing=100*np.median(mm),em=100*mm.std()))
pd.DataFrame(O).to_csv('tfin.csv',index=False); print(s[s.off==1][['src','plastics nb >.5','walls nb >.3']].to_string())
