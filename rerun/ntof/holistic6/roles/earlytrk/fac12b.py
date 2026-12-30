"""fac12b.py -- 12B efficiency factor on the r5 table at the new gain (run inside holistic4/captrk, writes to holistic6/earlytrk): fit of the plastic spectrum of capsule tracks, captures free, Emin 5,6,7 (as eff12g.py)"""
import sys; sys.path.insert(0,'.'); from eff12fit import *; import pandas as pd
LK=leak(); D=data('tube'); O=[]
for a in 'AC':
    for cl in ('par','ded'):
        q=D[(D.arm==a)&(D.ded==(cl=='ded'))]
        for WL in ((3,5),(5,8),(8,12),(5,12),(20,34)):
            if WL==(3,5) and cl=='ded': continue
            tw=tabw(q,a,cl,WL)
            for em in (5.,6.,7.):
                B=np.r_[np.arange(em,9.01,.4),9.8,10.6,11.6,13.5]
                for g in (.990,.996,1.000,1.002,1.006,1.012): r=fit(q,LK[a],WL,B,g); O.append(dict(arm=a,cls=cl,lo=WL[0],hi=WL[1],em=em,g=g,fac=r['a']/tw,e=r['ea']/tw,chi2=r['chi2'],ndf=r['ndf']))
O=pd.DataFrame(O); O.to_csv('../../holistic6/earlytrk/fac12b.csv',index=False)
for (lo,hi,em,g),z in O.groupby(['lo','hi','em','g']): w=1/z.e**2; m=(z.fac*w).sum()/w.sum(); print(lo,hi,em,g,'%.3f +- %.3f | A %.3f C %.3f | chi2 between %.1f/%d, fit %.0f/%d'%(m,w.sum()**-.5,*[(z.fac*w)[z.arm==a].sum()/w[z.arm==a].sum() for a in 'AC'],(((z.fac-m)/z.e)**2).sum(),len(z)-1,z.chi2.sum(),z.ndf.sum()))
