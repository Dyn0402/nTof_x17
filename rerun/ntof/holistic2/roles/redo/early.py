"""early.py -- what is left of the same-chamber pair fraction at 8-12 and 12-25 ms after the late (12B) fraction a and the accidentals. Accidentals: the fit b*(events per ms) of tof_fraction (>= 25 ms), scaled with the track rate per LIVE second (live seconds two/cache/live.csv, 8-12, 12-26, 26-76 ms). The scale is an extrapolation by a factor 3 to 7. With and without the points. -> early.csv"""
import numpy as np,pandas as pd
L=pd.read_csv('two/cache/live.csv').live_s.to_numpy(); live={8:L[0],12:L[1]*13/14,25:L[2]*51/50}; O=[]
for k,nm in (('ana_r4g','all'),('ana_r4np','no points')):
    d='/media/dylan/data/x17/holistic2/redo/%s/same_chamber/cmp_pass1/'%k; F=pd.read_csv(d+'cmp_tof_fit.csv').set_index('arm'); T=pd.read_csv(d+'cmp_tof_fraction.csv')
    for a in 'AC':
        t=T[T.arm==a]; l=t[t.lo>=25]; f=F.loc[a]; acc=f.b*np.average(l.rho,weights=l.n1); eacc=f.b_err/f.b*acc; Rl=np.average(l.rho,weights=l.n1)*50/live[25]       # track rate per live s, weighted as the fit
        for lo,hi in ((8,12),(12,25)):
            z=t[(t.lo>=lo)&(t.hi<=hi)]; n1,n2=z.n1.sum(),z.n2.sum(); R=n1/live[lo]; s=R/Rl; fr=n2/n1; x=fr-f.a-acc*s; e=np.sqrt(n2/n1**2+f.a_err**2+(eacc*s)**2); O.append(dict(sel=nm,arm=a,lo=lo,hi=hi,frac=100*fr,late=100*f.a,accidental=100*acc*s,e_acc=100*eacc*s,rate_live=R,factor=s,left=100*x,err=100*e))
O=pd.DataFrame(O); O.to_csv('early.csv',index=False); print(O.round(3).to_string())
