"""gaincomb.py -- drift at the knots from dedicated minus parasitic (dgain.py), scaled to the mean pulse, used as a constraint in the slice-gain fit (slicegain.py). Same for the time-only fit. tau per pulse type. -> gaincomb.csv"""
from slicegain import *; import dgain,io,contextlib
q=QQ.sum(0)/NB.sum(0); qm=QQ.sum()/NB.sum(); qw=(QQ.sum(0)*q).sum()/QQ.sum(); print('mean charge par, ded',q.round(3),'charge-weighted mean',qw.round(3)); R=[]
with contextlib.redirect_stdout(io.StringIO()): D={'E>3.3':dgain.run(quiet=True)}
for power in(1.,.5):
    fac=(QQ.sum(0)*q**power).sum()/QQ.sum()/(q[1]**power-q[0]**power)
    for m in('rate+shape','shape only'):
        o=D['E>3.3']; k=o['tm']>20; tm_=o['tm'][k]; B=np.c_[np.ones(k.sum()),np.array([np.interp(tm_,KN,np.eye(6)[i]) for i in range(K)]).T]
        if m=='rate+shape': V=np.linalg.inv(o['C'][np.ix_(k,k)]); g=o['g'][k]
        else: V=np.diag(1/o['es'][k]**2); g=o['s'][k]
        C=np.linalg.inv(B.T@V@B); v=C@B.T@V@g; x0=v[1:]*100*fac; Cx=C[1:,1:]*1e4*fac**2; print(f'drift ~ charge^{power}, {m}: factor {fac:.2f}; mean-pulse drift % at 20/25/32/42:',' '.join(f'{a:+.2f}+-{b:.2f}' for a,b in zip(x0,np.sqrt(np.diag(Cx)))))
        for lab in('from_3.3_MeV','from_2.5_MeV'):
            z=np.load(f'sg_{lab}.npz'); H,G,Dt,f0=z['H'],z['G'],z['D'],z['f0']; a=f0[1]+Dt@x0; ea=np.sqrt(f0[2]**2+Dt@Cx@Dt); P=np.linalg.inv(Cx); A=H/2+P; Ci=np.linalg.inv(A); x=Ci@(P@x0-G/2); t=f0[1]+Dt@x; e=np.sqrt(f0[2]**2+Dt@Ci@Dt); c2=G@x+x@H@x/2+(x-x0)@P@(x-x0)
            R.append(dict(power=power,method=m,sample=lab,tau0=f0[1],e0=f0[2],tau_direct=a,e_direct=ea,tau_comb=t,e_comb=e,dchi2=c2)); print(f'    {lab}: no drift {f0[1]:.2f}+-{f0[2]:.2f} | drift from ded-par only {a:.2f}+-{ea:.2f} | with the slices {t:.2f}+-{e:.2f}, gains',x.round(2),f'chi2 change {c2:.1f}')
pd.DataFrame(R).to_csv('gaincomb.csv',index=False)
et.RL=np.full(len(ED[2:])-1,.95)
for c,l in((1,'dedicated'),(0,'parasitic')):
    for e0 in(2,0): et.RL=np.full(len(ED[e0:])-1,.95); o=fitET(prep(ED[e0:],(20,79),cls=(c,)),smooth=SM); sh(f'{l} from {ED[e0]}',o)
# time only
for c,l in(((0,1),'all'),((1,),'dedicated'),((0,),'parasitic')):
    d=data(cls=c); cos=OG[:,es(3.3,7.5)].sum()/TOFF*d['nb']*1e-3
    for np_ in((4.,.5),(4.24,.1)): o=fit(d['n']-.7*d['x8']*.9*expo(d['T'],257.2),None,d['T'],cos+11.3*d['x8'],ec=np.hypot(1.6*d['x8'],cos*.01),extra=d['acc'],n_pri=np_); print('time only',l,np_,f"{o['tau']:.3f}+-{o['err']:.3f} n {o['n']:.2f}")
et.RL=np.full(len(ED[2:])-1,.95); d=prep(ED[2:],(20,79)); b=fitET(d,smooth=SM); X=flux(d,b); T=d['T']; tm=(T[1:]+T[:-1])/2; i=(ED[2:-1]>=3.29)&(ED[3:]<=7.51); X1=X[i].sum(0); dd=data(); cos=OG[:,es(3.3,7.5)].sum()/TOFF*dd['nb']*1e-3
s=[]
for k in range(K):
    h=np.interp(tm,KN,np.eye(6)[k]); a=[fit(dd['n']-v*.01*h*X1,None,dd['T'],cos+11.3*dd['x8'],ec=np.hypot(1.6*dd['x8'],cos*.01),extra=dd['acc'])['tau'] for v in(1,-1)]; s.append((a[0]-a[1])/2)
print('time only: dtau per % at the knots',np.round(s,3))
# walls: amplitude of the wall in 12B-dominated triggers against time
import glob; Q=[]
for f in sorted(glob.glob('../ev/2*.npz')):
    z=np.load(f)
    if 'T' in z.files and int(f[-10:-4]) in RUN: t=z['T']; t=t[(t['ctl']==0)&(t['E']>6.5)&(t['E']<13)&(t['t']>16)]; Q.append(t[['t','a','W','E']])
Q=np.concatenate(Q); SLW=np.array([16,20,25,32,42,55,79]); 
for lo,hi in((6.5,8.5),(8.5,13)):
    out=[]
    for a,b in zip(SLW[:-1],SLW[1:]):
        r=[]
        for A in range(4):
            u=(Q['a']==A)&(Q['E']>=lo)&(Q['E']<hi); ref=np.sort(Q['W'][u&(Q['t']>42)]); w=Q['W'][u&(Q['t']>=a)&(Q['t']<b)]; qs=np.linspace(.2,.8,25); r1=np.log(np.quantile(w,qs)/np.quantile(ref,qs)).mean(); bs=[np.log(np.quantile(w[np.random.default_rng(i).integers(0,len(w),len(w))],qs)/np.quantile(ref,qs)).mean() for i in range(40)]; r.append((r1,np.std(bs)))
        r=np.array(r); w=1/r[:,1]**2; out.append(f'{a}-{b}: {100*(r[:,0]*w).sum()/w.sum():+.2f}+-{100*w.sum()**-.5:.2f}')
    print(f'wall amplitude (quantiles 0.2-0.8) of triggers {lo}-{hi} MeV against 42-79 ms, %:',' '.join(out))
