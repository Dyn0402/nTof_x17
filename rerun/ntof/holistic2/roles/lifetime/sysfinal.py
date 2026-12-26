"""sysfinal.py T0 -- result and error table of the 12B lifetime (sample L, tail exponent marginalised) -> syst_final.csv, result.txt"""
import sys; from lp import *
t0=float(sys.argv[1]) if len(sys.argv)>1 else 20.; b=Lp(t0); tb=b['tau']; G=get(L,t0=t0); s=slow(L,G); stat=Lp(t0,s=(s[0],0.)); rows=[]
def add(l,v,c='',use=1): rows.append(dict(source=l,size=abs(v),used=use,comment=c)); print(f'{l:46s}{abs(v):.3f} {"" if use else "(check)"} {c}')
add('constant from 8Li (A8 +-1 sigma)',max(abs(Lp(t0,s=(s[0]+k*s[1],0.))['tau']-stat['tau']) for k in(-1,1)),f'{s[0]:.1f}+-{s[1]:.1f} Hz; without any 8Li tau = {Lp(t0,s=(0.,0.))["tau"]:.3f}')
add('capture tail, power law or Maxwell',b['half'],f'power {b["a"]["tau"]:.3f} (chi2 {b["a"]["chi2"]:.0f}), Maxwell {b["b"]["tau"]:.3f} (chi2 {b["b"]["chi2"]:.0f})')
q=[Lp(t0,w=w)['tau']-tb for w in(.25,1.)]; add('capture tail, width of the prior on n',max(map(abs,q)),f'0.25: {q[0]:+.3f}, 1.0: {q[1]:+.3f}')
q=[(t,Lp(float(t),s=(s[0],0.))) for t in(18,20,22,25,28,32) if t!=t0]; add('start time',np.std([x['tau'] for _,x in q]+[stat['tau']]),' '.join(f'{t}: {x["tau"]-stat["tau"]:+.3f}' for t,x in q))
Oc=d.O.copy(); O1=np.load('cube.npz')['O1']; q=[]
for i in(1,2,0): d.O=O1[:,i]; q.append(Lp(t0)['tau']-tb)
d.O=Oc; add('cosmic rays, gain in beam windows',max(map(abs,q)),f'+-1 sigma {q[0]:+.3f} {q[1]:+.3f}, uncorrected {q[2]:+.3f}')
q=[]
for f in(.98,1.02): g=dict(G); g['cos']=G['cos']*f; q.append(Lp(t0,g=g)['tau']-tb)
add('cosmic rays, rate +-2 %',max(map(abs,q)))
tm=(G['T'][1:]+G['T'][:-1])/2; q=[]
for tr in(10.,30.): g=dict(G); g['n']=G['n']/(1-1.32*.01*np.exp(-(tm-25)/tr)); q.append(Lp(t0,g=g)['tau']-tb)
add('gain drift of 1 % at 25 ms',max(map(abs,q)),f'recovery 10 ms {q[0]:+.3f}, 30 ms {q[1]:+.3f}')
p=L_(t0,x13=.011)['tau']-L_(t0)['tau']; add('13B, at most 1.1 % of 12B',p); g=dict(G); g['acc']=G['acc']*0; add('accidental pairs',Lp(t0,g=g)['tau']-tb); add('dead time, bins, clock',.003)
add('end of the fit at 65 ms',Lp(t0,t1=65.)['tau']-tb,'',0); f=L_(t0,free_const=True); f4=L_(t0,free_const=True,n=4.); add('constant free (no 8Li input)',f4['tau']-tb,f'n = 4: {f4["tau"]:.3f}+-{f4["err"]:.3f}; n free {f["tau"]:.3f}+-{f["err"]:.3f}',0); nf=L_(t0); add('exponent free, no prior',nf['tau']-tb,f'{nf["tau"]:.3f}+-{nf["err"]:.3f}, n = {nf["p"][4]*5:.2f}',0)
R=pd.DataFrame(rows); R.to_csv('syst_final.csv',index=False); u=R.used==1; sy=(R['size'][u]**2).sum()**.5; tau=tb; e=stat['err']; ln2=np.log(2); z=(tau-29.142)/np.hypot(e,sy)
x=f'tau = {tau:.3f} +- {e:.3f} (stat, tail) +- {sy:.3f} (syst) ms ; T1/2 = {tau*ln2:.3f} +- {e*ln2:.3f} +- {sy*ln2:.3f} ms ; chi2 {b["chi2"]:.0f}/{b["ndf"]} ; n = {b["n"]:.2f} ; evaluated 29.142 +- 0.029: {z:+.2f} sigma ; from {t0:.0f} ms ; runs {len(d.R)} ; bunches {int((d.R.nb0+d.R.nb1).sum())} ; events {G["nev"]:.0f}, of them 12B {(P(G["T"],tau)*0+0).sum():.0f}'; open('result.txt','w').write(x); print(x); np.save('result.npy',[tau,e,sy,t0])
