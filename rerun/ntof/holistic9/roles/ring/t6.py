from t1 import *
def chord(q,g):
    a=q.a2l.to_numpy(); P=q[['X2','Y2','Z2']].to_numpy(float)-CAP; n=np.where(np.isin(a,('A','C')),2,0); r=np.arange(len(P)); d=np.abs(P[r,n]); return P[r,2-n]/d,P[:,1]/d
w,m,s=data(),model(),cx(); w['vy']=w.Vy+35; w=w[~w.gr].copy(); w['a2l']=w.arm2
M2=mid(vec(w,'p0',2),vec(w,'d',2),w.arm2.to_numpy()); w[['X2','Y2','Z2']]=M2; w['su'],w['sv']=chord(w,0)
nn=np.where(np.isin(w.arm2,('A','C')),2,0); D2=vec(w,'d',2); r=np.arange(len(w)); w['tu']=D2[r,2-nn]/np.abs(D2[r,nn]); w['tv']=D2[:,1]/np.abs(D2[r,nn])
if __name__=='__main__':
    P=pd.concat([pd.read_parquet(f'../../holistic6/neigh/sim/r2_{i}_{j}_tracks.parquet',columns=['event']).tail(1) for i in (1,2,3) for j in (1,2)]) if 0 else None
    print(m.columns.tolist())
    m['chord']=np.maximum(m.su.abs(),m.sv.abs()); w['chord']=np.maximum(w.su.abs(),w.sv.abs()); B=[0,.2,.35,.45,.5,.55,.6,.7,.8,1.,3]
    for nm,k in (('c1<20 no cut',lambda q:q.c1.abs()<20),('c1<20 |c2|<45 no cut',lambda q:(q.c1.abs()<20)&(q.c2.abs()<45)),('c1<20 |c2| 45-250',lambda q:(q.c1.abs()<20)&(q.c2.abs()>45)),('RING 0-60',lambda q:(q.doca<20)&(q.vy.abs()<45)&(q.vax<60)),('RING 60-150',lambda q:(q.doca<20)&(q.vy.abs()<45)&q.vax.between(60,150))):
        for l in ('all','A','B','C','D'):
            f=lambda q:k(q)&((q.a2l==l)|(l=='all')); d=np.histogram(w.chord[f(w)],B)[0]; a=np.histogram(m.chord[f(m)],B,weights=m.w[f(m)])[0]; print(nm if l=='all' else '   ',l,'data',d.tolist(),'model',a.round(1).tolist())
