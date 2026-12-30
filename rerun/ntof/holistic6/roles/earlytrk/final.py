"""final.py -- second version: bin-to-bin error of live fraction and efficiency table 2 % before and 1 % after 12 ms (the first, final_first.*, had .7 % everywhere).  corrected data / Geant4 of capsule capture tracks, full covariance, p values -> final.csv, final_cov.csv, fig_final.png"""
import numpy as np,pandas as pd; from scipy.stats import chi2; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C4='../../holistic4/captrk/'; REC=dict(A=.895,C=.842); ED=pd.read_csv(C4+'edges.csv').set_index('arm').new_over_old; P={f:pd.read_csv(C4+f'peak_e{f:.2f}.csv') for f in (1.00,1.03,1.07)}; OF=pd.read_csv(C4+'offcomp.csv'); IP=pd.read_csv('ipc.csv').groupby('arm').rel.sum(); BN={(3,5):1.137,(5,8):1.049}
FE,EF,EF0=1.04,.035,.08      # efficiency factor and error before 9 ms; .08 at 3-5 ms, where A and C differ
LEAK,ELEAK=.05,.025; CARB=1.01; HALL=1.0; T=((3,5),(5,8),(8,10),(10,12),(12,14),(14,16))
COM=dict(offset=.17,flux=.07,aluminium_nose=.05,hall=.04,reconstruction=.04,edges=.029,room_g4stat=.015); com=np.sqrt(sum(v*v for v in COM.values()))
def r(f,lo,hi,arms,cls):
    q=P[f]; q=q[(q.cls==cls)&(q.lo>=lo)&(q.hi<=hi)&q.arm.isin(list(arms))]; k=q.arm.map(REC); pr=(q.pred/k*q.arm.map(ED)*(1+q.arm.map(IP))).sum()*CARB*HALL*BN.get((lo,hi),.997); d=(q.caps/k).sum(); off=((q.total-q.caps)/k).sum(); return (d-LEAK*off)/pr,((q.err/k)**2).sum()**.5/pr,off/pr,pr
def val(lo,hi,arms='AC',cls=None):
    c=cls or ('par' if hi<=8 else 'both'); a,b=r(1.03,lo,hi,arms,c),r(1.07,lo,hi,arms,c); s=(b[0]-a[0])/.04; return a[0]+s*(FE-1.03),a[1],a[2],a[3],-s
O=[]
for lo,hi in T:
    x,s,off,pr,sl=val(lo,hi); l=OF[(OF.lo<=lo)&(OF.hi>=hi)].iloc[0] if not len(OF[(OF.lo==lo)]) else OF[OF.lo==lo].iloc[0]; b12=l.late/l.pred*1.0; tot=x+b12
    O.append(dict(lo=lo,hi=hi,ratio=x,stat=s,eff=sl*(EF0 if lo==3 else EF),b12=.01*b12,live=(.02 if hi<=12 else .01)*tot,leak=ELEAK*off,A=val(lo,hi,'A')[0],C=val(lo,hi,'C')[0],par=val(lo,hi,cls='par')[0],ded=val(lo,hi,cls='ded')[0] if lo>=8 else np.nan,captrk={3:1.93,5:1.55,8:1.73,10:1.53,12:1.28,14:.97}[lo]))
O=pd.DataFrame(O); V=np.diag(O.stat**2+O.live**2)
for c in ('eff','b12','leak'): V=V+np.outer(O[c],O[c])
O['point']=np.sqrt(np.diag(V)); O['common']=com*O.ratio; O['err']=np.hypot(O.point,O.common); O.round(3).to_csv('final.csv',index=False); np.savetxt('final_cov.csv',V,delimiter=',',fmt='%.5f')
print(O.round(2).to_string()); print('common %.3f'%com)
x=O.ratio.to_numpy(); y=np.log(x)
def tests(V,com,sc=1.,sel=slice(None),lab=''):
    z=np.log(x*sc)[sel]; W=(V/np.outer(x,x))[sel][:,sel] if not isinstance(sel,slice) else V/np.outer(x,x); n=len(z); one=np.ones(n); full=W+com**2; c1=z@np.linalg.solve(full,z); Wi=np.linalg.inv(W); m=(one@Wi@z)/(one@Wi@one); c2=((z-m)@Wi@(z-m)); e=np.sqrt(1/(one@Wi@one)+com**2); print('%-34s all = 1: chi2 %.1f/%d p %.4f | all equal: chi2 %.1f/%d p %.4f | mean %.2f, %.1f sigma above 1 (+- %.0f %%)'%(lab,c1,n,chi2.sf(c1,n),c2,n-1,chi2.sf(c2,n-1),np.exp(m),m/e,100*e)); return c1,c2
tests(V,com,lab='adopted offset (10.9, 7.0)'); tests(V,np.sqrt(com**2-.17**2+.17**2),1/1.21,lab='offset of the room runs (10, 4.5)'); 
def alt(cls):
    q=[val(lo,hi,cls=cls) for lo,hi in T]; return np.array([a[0] for a in q])
xs=x.copy(); x=alt('par'); tests(V*np.outer(x/xs,x/xs),com,lab='parasitic pulses only, all bins'); tests(V*np.outer(x/xs,x/xs),com,1/1.21,lab='same, offset (10, 4.5)'); x=xs
tests(V,com,sel=np.arange(1,6),lab='without 3-5 ms'); tests(V,com,sel=np.arange(1,4),lab='5-12 ms only'); tests(V,np.sqrt(com**2-.17**2),1/1.58,lab='offset of tracks alone (6.8, 1.5)')
s=np.sqrt(com**2-.17**2)
f,ax=plt.subplots(figsize=(6.9,4.4)); t=np.sqrt(O.lo*O.hi); ax.fill_between([3,16],1/(1+com),1+com,color='#ddd',lw=0,label='common error of the prediction, 21 %' if round(com*100)==21 else f'common error of the prediction, {com*100:.0f} %'); ax.axhline(1,color='#999',lw=.8); ax.errorbar(t,O.ratio,O.point,xerr=[t-O.lo,O.hi-t],fmt='o',color='#2a6fbb',capsize=2,label='corrected, beam offset (10.9, 7.0) mm'); ax.plot(t*1.02,O.ratio/1.21,'s',mfc='none',color='#c44',label='same, offset (10.0, 4.5) mm of the room runs'); ax.plot(t*.98,O.captrk,'_',ms=12,color='#555',label='round 4'); ax.set_xscale('log'); ax.set_xticks([3,5,8,10,12,14,16],['3','5','8','10','12','14','16']); ax.minorticks_off(); ax.set(xlabel='time since the flash (ms)',ylabel='data / Geant4 (chambers A + C)',ylim=(0,2.8)); ax.legend(frameon=False,fontsize=9); f.tight_layout(); f.savefig('fig_final.png',dpi=150)
