"""al28.py -- late tags of 1.0-1.5 MeV: constant part = 28Al (1.78 MeV photon + beta) + cosmic; falling part = 12B, captures. Partner share of the 28Al part. Also 3-7 MeV W / P by own track class not needed."""
from lib10 import *; import json; from scipy.optimize import lsq_linear
E=np.r_[30:79.1:3.5]; 
for lo,hi in((1.0,1.3),(1.3,1.6),(1.8,2.4)):
    n=np.zeros(len(E)-1); y=np.zeros((4,len(E)-1)); nb=0; co=[]
    for r in(224570,224600):
        d=load(r); nb+=int(d['nL']); o,_=offs({k:d[k] for k in('K','C','E','T')}); o=np.nan_to_num(o); T,i,j,dt=pairs(d,lo,hi,lambda t:(t>30)&(t<79)); C=d['C'].astype(int); x=dt-o[C[T[i]],C[j]]; k=kind(C[T[i]],C[j]); on=np.abs(x)<W; of=(np.abs(x)>70)&(np.abs(x)<310); t=d['T'][T]; n+=np.histogram(t,E)[0]
        for z in range(4): y[z]+=np.histogram(t[i[on&(k==z)]],E)[0]-F*np.histogram(t[i[of&(k==z)]],E)[0]
    # cosmics: same energy, beam-off
    Nc=0; Yc=np.zeros(4); Lc=0
    for r in(224678,224679,224680,224681,224682,224683):
        d=load(r); b=d['K']%1e9; m=b>5e6; d={k:d[k][m] for k in('K','C','E','T')}; o=np.nan_to_num(np.load('run/off_cos.npy')); T,i,j,dt=pairs(d,lo,hi); C=d['C'].astype(int); x=dt-o[C[T[i]],C[j]]; k=kind(C[T[i]],C[j]); on=np.abs(x)<W; of=(np.abs(x)>70)&(np.abs(x)<310); Nc+=len(T); Yc+=[(on&(k==z)).sum()-F*(of&(k==z)).sum() for z in range(4)]; Lc+=int(load(r)['nL'])*.0749
    live=nb*np.diff(E).sum()*1e-3; A=np.c_[29.14*(np.exp(-E[:-1]/29.14)-np.exp(-E[1:]/29.14)),np.diff(E)]
    def fit(v): w=1/np.maximum(v,1); Ci=np.linalg.inv((A.T*w)@A); p=Ci@(A.T*w)@v; return p[1]*49,np.sqrt(Ci[1,1])*49,p[0]*A[:,0].sum()
    N,eN,N12=fit(n); al=N-Nc/Lc*live; print(f'{lo}-{hi} MeV: late tags {n.sum():.0f}, falling {N12:.0f}, constant {N:.0f}+-{eN:.0f}, of it cosmic + room {Nc/Lc*live:.0f} -> 28Al {al:.0f}')
    s=[fit(v) for v in y]; print('   partners constant - cosmic per 100 28Al tags',[('%s %.2f+-%.2f'%(KN[z],100*(s[z][0]-Yc[z]/Lc*live)/al,100*s[z][1]/al)) for z in range(4)],' falling per 100',[round(100*s[z][2]/N12,2) for z in range(4)],'total raw',[int(v.sum()) for v in y])
