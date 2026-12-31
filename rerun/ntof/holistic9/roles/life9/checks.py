"""checks.py -- all checks as differences to the hidden primary."""
from life import *; import json; R=B.RUN; con=consts(); cl=lowc(con[0][1]); P=fit(con=con,cl=cl); t0=P['tau']; O={}
def sh(l,o): O[l]=(o['tau']-t0,o['err'],o['chi2'],o['ndf']); print(f"{l:34s} {o['tau']-t0:+.2f} err {o['err']:.2f} chi2 {o['chi2']:.0f}/{o['ndf']} d {o['d']:+.2f}",flush=True)
f=lambda **k:fit(con=con,cl=k.pop('cl',cl),**k)
for t in(16,18,20,22,25,28,32): sh(f'from {t} ms',f(t=(t,79)))
sh('20-65 ms',f(t=(20,65)))
for a in range(4): b=[2*a,2*a+1]; sh('arm '+'ABCD'[a]+' own constants',fit(bars=b))
sh('without C1',fit(bars=[0,1,2,3,5,6,7],con=con,cl=(cl[0]*7/8,0)))
for c in(0,1): sh(('parasitic','dedicated')[c],f(cls=(c,)))
g=np.arange(len(R)); 
for l,m in(('first half',g<47),('second half',g>=47),('even runs',R%2==0),('odd runs',R%2==1)): sh(l,f(w=m.astype(float)))
print('-- systematics'); 
for l,k in(('A8 -1 s',dict(a8=con[0][1]-con[1][1,1]**.5,ea=1e-3)),('A8 +1 s',dict(a8=con[0][1]+con[1][1,1]**.5,ea=1e-3)),('A8 fixed',dict(ea=1e-3)),('cosmics +.5 %',dict(cosadd=.074)),('cosmics -.5 %',dict(cosadd=-.074)),('C1 cosmics from beam runs',dict(cosadd=-.16)),('pairs +.3 Hz',dict(kl=.3,ekl=1e-3)),('pairs -.3 Hz',dict(kl=-.3,ekl=1e-3)),('d=0',dict(sd=1e-3)),('d=+.15',dict(d0=.15,sd=1e-3)),('d=-.15',dict(d0=-.15,sd=1e-3))): sh(l,f(**k))
sh('pairs: no 28Al',f(cl=lowc(con[0][1],al=False),al=False))
c2=(con[0].copy(),con[1]); 
z=consts(which='zero'); sh('A8 windows without protons only %.1f'%z[0][1],fit(con=z)); 
c0=(np.array([con[0][0],con[0][1],0.]),con[1]); sh('no short in main',fit(con=c0,cl=cl))
s_=(np.array([con[0][0],con[0][1],.15]),con[1]); sh('short in main .15',fit(con=s_,cl=cl))
for a in(-.01,.01): sh(f'rate at 20 ms {a:+.2f}, relax 30 ms',f(dg=lambda x,a=a:1+a*np.exp(-(x-20)/30)))
for E in((3.3,4.5),(4.1,7.5),(5.1,7.5)): sh(f'main {E}',f(E=E))
json.dump(O,open('checks.json','w'))
rng=np.random.default_rng(9); V=[]
for i in range(400): w=np.bincount(rng.integers(0,len(R),len(R)),minlength=len(R)).astype(float); o=f(w=w); V.append((o['tau']-t0,o['err'],o['chi2'],o['d'])); 
V=np.array(V); print('bootstrap by run: mean %.3f rms %.3f 68%% half %.3f ; formal err %.3f ; pull (formal) %.2f'%(V[:,0].mean(),V[:,0].std(),np.diff(np.percentile(V[:,0],[16,84]))[0]/2,V[:,1].mean(),(V[:,0]/V[:,1]).std())); np.save('boot.npy',V)
o=f(ea=1e-3,ekl=1e-3,sd=1e-3); print('formal, all priors fixed: %.3f'%o['err']); V2=[]
for i in range(300): w=np.bincount(rng.integers(0,len(R),len(R)),minlength=len(R)).astype(float); q=f(w=w,ea=1e-3,ekl=1e-3,sd=1e-3); V2.append(((q['tau']-o['tau']),q['err']))
V2=np.array(V2); print('bootstrap, priors fixed: rms %.3f pull %.2f'%(V2[:,0].std(),(V2[:,0]/V2[:,1]).std())); np.save('boot_fix.npy',V2)
