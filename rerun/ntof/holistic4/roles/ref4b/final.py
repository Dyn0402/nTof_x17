"""final.py -- summary numbers and fig_ref4b.png"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False})
M=pd.read_csv('../hard/missing.csv')
for p,q in M[M.t1<11.1].groupby('per'):
    y=q.missing/q.beam_n*1e5; s=np.hypot(q.e_data,q.e_g4)/q.beam_n*1e5; w=1/s**2; m=(y*w).sum()/w.sum(); print('missing per 1e5 beam neutrons, 1-11 ms',p,y.round(2).tolist(),'mean %.2f chi2 %.1f / %d'%(m,(((y-m)/s)**2).sum(),len(q)-1)); z=M[(M.per==p)&(M.t0>10.9)]; print('   after 11 ms',(z.missing/z.beam_n*1e5).round(2).tolist(),'+-',(np.hypot(z.e_data,z.e_g4)/z.beam_n*1e5).round(2).tolist())
C=pd.read_csv('comp.csv').query("bars=='all8'")
for e in('lead','nolead'):
    g=C[C.edge==e]; R=[]
    for p,q in g.groupby('per',sort=False): w=1/q.er**2; r=(q.r*w).sum()/w.sum(); s=w.sum()**-.5; R.append((r,s)); print(e,p,'non-H / H factor, mean over 1-20 ms %.2f +- %.2f'%(r,s))
    r,s=np.array(R).T; m=(r/s**2).sum()/(1/s**2).sum(); print('   common %.2f +- %.2f chi2 %.1f / 2; all 21 points chi2 %.1f / 20'%(m,(1/s**2).sum()**-.5,(((r-m)/s)**2).sum(),(((g.r-m)/g.er)**2).sum()))
# pairs calibrated on the late 12B of the same chamber: efficiency = data late / Geant4 true (> 24 mm, 6.5e6 decays of round 3, per tracked event)
T12=dict(A=(.369,.014),C=(.519,.017)); N=pd.read_csv('nth.csv').set_index(['sample','arm']); P=pd.read_csv('pairs4b.csv').query("half=='all' and fl==1"); SH=pd.read_csv('../captrk/pairs_final.csv').query("half=='all'").set_index(['arm','lo','hi']).share
for lo,hi in((8,10),(8,12),(12,25),(8,25)):
    for dv in(0,1):
        r=[]
        for a in 'AC':
            z=P[(P.arm==a)&(P.lo==lo)&(P.hi==hi)&(P['div']==dv)].iloc[0]; sh=SH[a,lo,hi]; t=sh*N.gt24['capsule',a]+(1-sh)*N.gt24['frames',a]; et=np.hypot(sh*N.e['capsule',a]/N.found['capsule',a]*N.gt24['capsule',a],(1-sh)*N.e['frames',a]/N.found['frames',a]*N.gt24['frames',a]); ef=z.q12B/T12[a][0]; x=z.cap/(t*ef); r.append((x,x*np.hypot(np.hypot(z.err/z.cap,et/t),.07)))
        r,s=np.array(r).T; print(lo,hi,'div' if dv else 'raw','A %.2f+-%.2f C %.2f+-%.2f mean %.2f +- %.2f'%(r[0],s[0],r[1],s[1],(r/s**2).sum()/(1/s**2).sum(),(1/s**2).sum()**-.5))
c=pd.read_csv('caps.csv'); f,ax=plt.subplots(1,3,figsize=(13.5,4)); g=lambda v:c[(c['var']==v)&(c.cls=='ded+par')&(c.lo>=5)]; b=g('chance off'); t=np.sqrt(b.lo*b.hi); x=ax[0]
x.fill_between(t,g('late +1%').ratio,g('late -3%').ratio,color='#d8d8d8',label='late part +1 to -3 %'); x.errorbar(t,b.ratio,np.hypot(b.rerr,.05*b.ratio),fmt='o',color='#2a6fbb',label='capsule tracks, A + C'); k=C[(C.per=='3He')&(C.edge=='lead')]; tk=np.sqrt(k.lo*k.hi); x.errorbar(tk,k.k,k.ek,fmt='s',mfc='w',color='#c44',label='plastics, not from hydrogen'); x.errorbar(tk,k.h,k.eh,fmt='^',mfc='w',color='#3a8f5c',label='plastics, from hydrogen'); x.set(ylabel='data / Geant4, $^3$He capsule')
for p,col,o,l in(('none','#777','o','no target'),('B4C','#3a8f5c','s','B$_4$C'),('3He','#c44','D','$^3$He')): q=C[(C.per==p)&(C.edge=='lead')]; ax[1].errorbar(np.sqrt(q.lo*q.hi)*dict(none=.97,B4C=1,**{'3He':1.03})[p],q.r,q.er,fmt=o,mfc='w',color=col,label=l)
ax[1].set(ylabel='factor of other captures / factor of hydrogen')
for x in ax[:2]: x.axhline(1,color='#999',lw=.8); x.set_xscale('log'); x.set_xticks([1,2,5,10,20],['1','2','5','10','20']); x.minorticks_off(); x.set_xlabel('time since the flash (ms)'); x.legend(frameon=False,fontsize=8.5); x.set_ylim(0,3.5)
q=pd.read_csv('tail.csv'); q=q[(q.a<1.1)&(q.c>10)&q.run.isin([224457,224570])]; B=['A1','A2','B2','C1','C2','B1','D1','D2']; x=ax[2]
for r,col,l,dx in((224457,'#c44','run 224457 (before production)',-.1),(224570,'#2a6fbb','run 224570 (production)',.1)): z=q[q.run==r].set_index('bar').loc[B]; x.errorbar(np.arange(8)+dx,z['tail'],z.err.abs(),fmt='o',color=col,label=l)
x.axhspan(.13,.19,color='#ddd',alpha=.6,lw=0,label='Geant4'); x.set_xticks(range(8),B); x.set(ylabel='pulses 7-9 MeV / 5-7 MeV, 1-11 ms',ylim=(-.05,.35)); x.legend(frameon=False,fontsize=8.5); f.tight_layout(); f.savefig('fig_ref4b.png',dpi=150)
