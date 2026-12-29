"""corr.py -- published fits (time only, energy-time from 3.3 and 2.5 MeV) on event energies corrected with a gain function: refit(gfun) ; gfun(i,E,t) = gain change in %"""
import sys,os,numpy as np,io,contextlib
H0='/media/ucla/work/ntof_pass2/holistic4/halflife/'; sys.path[:0]=[H0+'r2',H0]; os.chdir(H0+'r2'); import base,et; from et import *; os.chdir(H0)
from load_util import mV_of,E_of
EV=np.load(H0+'w/ev.npy',mmap_mode='r'); EV=EV[(EV['t']>=16)&(EV['E']>2.2)]; I=EV['i'].astype(int); IR=np.searchsorted(RUN-224500,EV['r']); IT=np.floor(EV['t']-TB[0]).astype(int); IC=EV['c'].astype(int); OR=base.H.copy(); SM=(.3,12.,.05); MV=mV_of(I//2,I%2,EV['E'].astype(float)); e0=np.searchsorted(EB,2.5-1e-6); NT=len(TB)-1; NE=len(EB)-1; SH=(len(RUN),8,NE,NT,2)
def setE(E2):
    j=np.searchsorted(EB,E2,'right')-1; k=(j>=e0)&(j<NE)&(E2<20)&(IT<NT); h=np.bincount(np.ravel_multi_index((IR[k],I[k],j[k],IT[k],IC[k]),SH),minlength=np.prod(SH)).reshape(SH); n=OR.copy(); a=EB[:-1]<20-1e-6; a[:e0]=False; late=TB[:-1]>=16; ix=np.ix_(range(SH[0]),range(8),np.flatnonzero(a),np.flatnonzero(late),range(2)); n[ix+(0,)]=h[ix]; base.H[...]=n; et.H[...]=n
def corrected(g):
    if g is None: return EV['E'].astype(float)
    return E_of(I//2,I%2,MV/(1+.01*g(I,EV['E'].astype(float),EV['t'].astype(float))))
AR=dict(A=(4.10,.70),B=(2.04,.60),C=(3.08,.62),D=(2.02,.64))
def f1(t=(20,79),E=(3.3,7.5),bars=range(8),a8=11.3,ea=1.6,li9=.7,cls=(0,1),runs=None,tail='power',n_pri=(4,.5),cosf=1.):
    d=data(E=E,t=t,bars=bars,cls=cls,runs=runs); cos=cosf*OG[list(bars)][:,es(*E)].sum()/TOFF*d['nb']*1e-3; f=1. if E==(3.3,7.5) else FR(E); n=d['n']-li9*a8/11.3*f*d['x8']*.9*expo(d['T'],257.2); o=fit(n,None,d['T'],cos+a8*f*d['x8'],ec=np.hypot(ea*f*d['x8'],cos*.01),extra=d['acc'],tail=tail,n_pri=n_pri); return o['tau'],o['err'],o['chi2'],o['ndf'],o['n']
def FR(E): 
    h=base.H[:,:,:,ts(40,60)][...,0].sum((0,1,3,4))/20-OG.sum(0)/TOFF*NB.sum()*1e-3; return h[es(*E)].sum()/h[es(3.3,7.5)].sum()
def f2(e=2,t=(20,79),a8=(11.3,1.3),li9=.7,bars=range(8),cls=(0,1),runs=None,**k):
    et.RL=np.full(len(ED[e:])-1,.95); d=prep(ED[e:],t,bars=bars,cls=cls,runs=runs); b=fitET(d,a8=a8,smooth=SM,**k)
    if li9: d=dict(d); d['N']=np.maximum(d['N']-li9*(a8[0]/11.3)*d['x8']*.94/1.04*b['s8'][:,None]*expo(d['T'],257.2),0); b=fitET(d,a8=a8,smooth=SM,**k)
    return b['tau'],b['err'],b['chi2'],b['ndf'],b['a8']
def both(lab,**k):
    a,b,c=f1(),f2(2),f2(0); print(f"{lab:46s} time-only {a[0]:.2f}+-{a[1]:.2f} ({a[2]:.0f}/{a[3]}) | E-t 3.3 {b[0]:.2f}+-{b[1]:.2f} ({b[2]:.0f}/{b[3]}) | E-t 2.5 {c[0]:.2f}+-{c[1]:.2f} ({c[2]:.0f}) | recipe mean {(a[0]+b[0])/2:.2f}",flush=True); return a[0],b[0],c[0],a[2],b[2],c[2]
