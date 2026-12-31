"""fix.py -- corrects simtracks_uncorrected.parquet -> simtracks.parquet, closure.csv. (a) slope cut of the data after smearing; tracks lost by smearing are compensated by those entering, so the rate is kept per arm and side; (b) every beam point: weight of captures from < 2 eV source neutrons only (the points are theirs), scaled by HI (near / beyond 1.3 m, on / off capsule) for the > 2 eV part taken from the full hall runs"""
import os,sys; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; os.chdir('/media/ucla/work/ntof_pass2/holistic10/gamma10'); sys.path[:0]=['.',ME]; import numpy as np,pandas as pd,src
src.T='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/offcap10/'
P=src.points2('3he',False); Q=src.points2('3he',False,True); assert (P.x==Q.x).all(); th=np.divide(Q.W,P.W,out=np.zeros(len(P)),where=P.W>0)
d=pd.read_parquet(ME+'simtracks_uncorrected.parquet'); h=(d.set=='halo').to_numpy(); d['th']=1.; d.loc[~h,'th']=np.asarray(th)[d.pt.to_numpy()[~h]]; far=(np.sqrt(d.sx**2+d.sy**2+d.sz**2)>1300)&~h; d['far']=far
R={2:.895,3:.842}; rec=d.arm.map(R).fillna(.87); k=d.t.between(3,16)&d.off&~h; S=lambda m,w:(w[m].sum(),(w[m]**2).sum()**.5); w0=d.wt/rec
gap={0:26.7,1:31.4,2:27.7,3:29.1}; hi={}; lo={}
for v in('new','old'):
    r=pd.read_parquet(ME+f'room_{v}.parquet'); r=r[(r.kind!=3)&r.ms.between(3,16)&(r.s=='3He')].copy(); r['wt']=r.w*r.trig; g=r.arm.map(gap); um=r.u+r.tu*g; vm=r.v+r.tv*g; p=um-239.6*r.tu; m=p[(p.abs()<60)&r.name.str.startswith('He3Cap')].groupby(r.arm).median(); r=r[((p-r.arm.map(m)).abs()>40)&(r.tu.abs()<.5)&(r.tv.abs()<.5)&(um.abs()<200)&(vm.abs()<200)]; f=np.sqrt(r.x**2+r.y**2+r.z**2)>1300
    for F in(0,1): hi[v,F]=S((f==F)&(r.E0>2),r.wt); lo[v,F]=S((f==F)&(r.E0<2),r.wt)
a=.64; HI={}; EH={}
for F in(0,1):
    H=a*hi['old',F][0]+(1-a)*hi['new',F][0]; e=np.hypot(a*hi['old',F][1],(1-a)*max(hi['new',F][1],.35)); T=S(k&(far==bool(F)),w0*d.th)[0]; HI[F]=(T+H)/T; EH[F]=e; print('place',F,'> 2 eV %.2f +- %.2f, factor %.2f'%(H,e,HI[F]))
O=[]
for F,n in((0,'within 1.3 m'),(1,'beyond 1.3 m')):
    m=k&(far==bool(F)); O.append(dict(place=n,gun_all=S(m,w0)[0],e_gun_all=S(m,w0)[1],gun_lt2eV=S(m,w0*d.th)[0],e_gun_lt2eV=S(m,w0*d.th)[1],**{f'{q}_{v}_{c}':D[v,F][i] for v in('new','old') for q,D in(('lt2eV',lo),('gt2eV',hi)) for i,c in((0,'w'),(1,'e'))}))
C=pd.DataFrame(O); C.to_csv(ME+'closure.csv',index=False); print('four arms, no REC, off capsule, 3-16 ms, no beam edge'); print(C.round(2).T.to_string())
fac=np.where(far,HI[1],np.where(d.off,HI[0],1.)); d['wt']=np.where(h,d.wt,d.wt*d.th*fac); ok=((d.TX.abs()<.5)&(d.TY.abs()<.5))|~d.arm.isin([2,3]); g=[d.arm,d.off]; s=d.wt.groupby(g).transform('sum')/d.wt.where(ok,0.).groupby(g).transform('sum'); d['wt']*=s; d=d[ok]; d.to_parquet(ME+'simtracks.parquet')
q=d[d.t.between(3,16)&(d.arm>1)&d.off]; print('A+C off with REC',S(q.t>0,q.wt),'> 2 eV error A+C',np.hypot(EH[0],EH[1])*.87/2,'edge',q.wt[q.set=='halo'].sum())
