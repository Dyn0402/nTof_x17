"""simobs.py -- simulated A-C crossing electrons with the pulses of both arms (scint_cal, period=prod), geometry of the pairs (doca, vax, vy, open; muon angle errors, s=0). One row per ordered pair (arm1 = trigger). -> cache/sim.parquet"""
from xs import *; import scint_cal_snap as SC; L='DBAC'
def readp(b,seed):
    N=simlib.nev(b); A=pd.read_parquet(b+'_arms.parquet',columns=['event','arm','g0','g1','g2','g3','pL','pR']); A=A[A.arm>1]; t=pd.read_parquet(b+'_tracks.parquet',columns=['event','arm','track','ke','gx','gy','gz','px','py','pz','w_lo','w_hi','tu','tv','e_keV'])
    t=t[(t.w_hi-t.w_lo>=20)&(t.tu.abs()<.5)&(t.tv.abs()<.5)&(t.arm>1)].sort_values('ke',ascending=False).drop_duplicates(['event','arm']); o=[]
    for a in (2,3):
        z=A[A.arm==a]; rng=np.random.default_rng([seed,a]); 
        if len(z)==0: continue
        tr,p,w=SC.triggers(z[['pL','pR']].to_numpy(float),z[['g0','g1','g2','g3']].to_numpy(float),L[a],rng,period='prod'); E=np.stack([SC.plastic_MeV(p[:,i],f'{L[a]}{i+1}',period='prod')[0] for i in (0,1)],1)
        ov=(p>[SC.edge(f'{L[a]}{i+1}') for i in (0,1)]).any(1); o.append(pd.DataFrame(dict(event=z.event.to_numpy(),arm=a,tr=np.asarray(tr),mv=w.max(1),pE=E.max(1),pS=E.sum(1),pB=E.argmax(1)+1,ov=ov)))
    o=pd.concat(o).merge(t,on=['event','arm']); e=pd.read_parquet(b+'_events.parquet',columns=['event','x','y','z']).rename(columns=dict(x='bx',y='by',z='bz')); o=o.merge(e,on='event').merge(pd.read_parquet(b+'_w.parquet'),on='event'); return o,N
def build(classes=('pl','wa','li','ls','ch'),parts=('in','box','iso'),fld=FLD):
    J=[]
    for c in classes:
        for p in parts:
            fs=files(c,p); X=[];NN=0
            for i,b in enumerate(fs): o,n=readp(b,100*parts.index(p)+i); o['f']=i; X.append(o); NN+=n
            if not X: continue
            o=pd.concat(X); x=o[o.tr]; y=o[o.mv>12]; j=x.merge(y,on=['f','event','bx','by','bz','wt','T'],suffixes=('1','2')); j=j[j.arm1!=j.arm2]; j['w0']=j.wt*np.where(j.tr2,.5,1.)*fld[c]/NN; j['cls']=c; j['part']=p; J.append(j)
    j=pd.concat(J,ignore_index=True); r=np.random.default_rng(5); X=[]
    for i in '12':
        a=j['arm'+i].to_numpy(); P=j[[f'g{q}{i}' for q in 'xyz']].to_numpy(float); v=j[[f'p{q}{i}' for q in 'xyz']].to_numpy(float); T=v[:,:2]/v[:,2:]; e=np.zeros_like(T)
        for l,c in ((2,'A'),(3,'C')): e[a==l]=simlib.err(T[a==l],c,r,'cos',0.)
        T=T+e; d=np.c_[T,np.ones(len(T))]*np.sign(P[:,2])[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]; j['tx'+i]=T[:,0]; j['ty'+i]=T[:,1]; j['inward'+i]=(P*v).sum(1)<0
    do,V,c=simlib.lines(*X); v=V-simlib.CAP; j['doca']=do; j['vax']=np.linalg.norm(v-(v@simlib.AX)[:,None]*simlib.AX,axis=1); j['vy']=v[:,1]; j['open']=np.degrees(np.arccos(np.clip(c,-1,1)))
    e1=j.inward1.to_numpy()
    for c in ('pE','pB','pS','ov','mv','ke','e_keV','arm'): j[c+'_in']=np.where(e1,j[c+'1'],j[c+'2']); j[c+'_out']=np.where(e1,j[c+'2'],j[c+'1'])
    j['trig_in']=e1; j['odd']=j.inward1==j.inward2; j['born_in']=np.where(j.bz>0,2,3)==j.arm_in; return j
if __name__=='__main__': j=build(classes=('pl','wa','li','ls')); j.to_parquet('cache/sim.parquet'); print(len(j),j.groupby(['cls','part']).w0.agg(['size','sum']),'odd',np.average(j.odd,weights=j.w0),'born at entry',np.average(j.born_in,weights=j.w0))
