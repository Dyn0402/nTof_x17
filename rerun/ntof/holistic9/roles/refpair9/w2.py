"""walls alone: neighbour wall cluster (>12 mV) per own trigger with good track, 26-76 ms; data against Geant4 (capsule 12B + 12B born in the counters), by distance of the trigger line from the capsule axis"""
import numpy as np,pandas as pd,glob,os,sys
HOME=os.getcwd(); CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX)
def dax(P,D): n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; return np.abs(((P-CAP)*n).sum(1))
t=pd.concat([pd.read_parquet(f'wn_{i}.parquet') for i in range(4)]); T0=len(pd.read_parquet('trig.parquet',columns=['ms'])); t=t[t.y1.notna()]; w=pd.concat([pd.read_parquet(f'wh_{i}.parquet') for i in range(4)],ignore_index=True); w['tag']=0; FR=len(t)/T0; print('subset',len(t),'of',T0)
w['dt']=w.y-w.y1; w=w[~(w.arm1+w.arm2).isin(['AC','CA','BD','DB'])].copy(); w['lab']=w.arm1+'>'+w.arm2
z0=dict(AB=22.,AD=10.,BC=-8.5,CD=-6.); w['l']=[x+(z0[a+b] if a<b else -z0[b+a]) for x,a,b in zip(w.dt,w.arm1,w.arm2)]
print('time hist all, mv>12',np.histogram(w.l[w.mv>12],np.arange(-20,21,2))[0].tolist())
for l_ in sorted(w.lab.unique()): print(l_,np.histogram(w.l[w.lab==l_],np.arange(-12,13,2))[0].tolist())
def rate(tt,ww,mv=12,hi=1e9):
    q=ww[(ww.mv>mv)&(ww.mv<hi)]; on=q[q.l.abs()<6].drop_duplicates(['run','event_id','tag','lab']); of=q[q.l.abs().between(100,900)]; return len(on),len(of)*12/1600
R=[]
C=((0,1e9),(0,20),(20,45),(45,1e9))
L=['A>B','A>D','B>A','B>C','C>B','C>D','D>A','D>C']
for l in L:
    for lo,hi in C:
        nt=((t.arm1==l[0])&(t.c>=lo)&(t.c<hi)).sum(); q=w[(w.lab==l)&(w.c>=lo)&(w.c<hi)]; on,off=rate(t,q); R.append(dict(lab=l,lo=lo,nt=nt,on=on,off=off,d=(on-off)/nt,ed=on**.5/nt))
R=pd.DataFrame(R)
P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; os.chdir(P2); sys.path.insert(0,P2); import simlib as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; Lt=np.array(list('DBAC'))
def meas(x,rng):
    a=x.arm.to_numpy(); P=x[['gx','gy','gz']].to_numpy(float); v=x[['px','py','pz']].to_numpy(float); e=x.ke.to_numpy(float); z=a>=2; n=np.where(z,v[:,2],v[:,0]); T=np.stack([np.where(z,v[:,0],v[:,2])/n,v[:,1]/n],1); g=.08*(e+.511)/(e*(e+1.022)); E=np.zeros_like(T)
    for i in range(4): m=a==i; E[m]=S.err(T[m],Lt[i],rng,'cos',0.)
    T=T+E+rng.standard_t(5,size=T.shape)/1.12*g[:,None]; ok=np.abs(T).max(1)<.5; D=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1); D/=np.linalg.norm(D,axis=1)[:,None]; return dax(P,D),ok
def sim(b):
    s,N=S.read(b); rng=np.random.default_rng(4); x=s[s.tr&s.trk].reset_index(drop=True); x['c'],ok=meas(x,rng); x=x[ok]; j=x[['id','arm','tr','c']].merge(s[s.wall][['id','arm','tr']],on='id',suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~(j.arm1+j.arm2).isin([1,5])]; j['lab']=[Lt[a]+'>'+Lt[b_] for a,b_ in zip(j.arm1,j.arm2)]; x['A']=Lt[x.arm]; return x,j,N
x,j,N=sim([X+k for k in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]); print('sim triggers',len(x),'neighbour walls',len(j),'of them also triggering',j.tr2.mean().round(3))
R['s']=[((j.lab==l)&(j.c>=lo)&(j.c<dict(C)[lo] if lo or i%4 else True)).sum()/((x.A==l[0])&(x.c>=lo)&((x.c<dict(C)[lo]) if lo or i%4 else True)).sum() for i,(l,lo) in enumerate(zip(R.lab,R.lo))]
R['ns']=[((j.lab==l)&(j.c>=lo)&((j.c<dict(C)[lo]) if lo or i%4 else True)).sum() for i,(l,lo) in enumerate(zip(R.lab,R.lo))]
# fix dict clash for lo=0 (all / <20)
for i in range(len(R)):
    lo,hi=C[i%4]; l=R.lab[i]; k=(j.lab==l)&(j.c>=lo)&(j.c<hi); R.loc[i,'ns']=k.sum(); R.loc[i,'s']=k.sum()/((x.A==l[0])&(x.c>=lo)&(x.c<hi)).sum(); R.loc[i,'hi']=hi
# born in the counters: normalised to the A-C side band as cx.py, without the efficiency of the second track
F=dict(plastic=85985,wall=38871,liquid=139281,lsvessel=53675); FB=dict(plastic=86296,wall=39409,liquid=140025,lsvessel=54576,chamber=39242); CW=dict(plastic=1.,wall=.25/.452,liquid=2.164/1.62,lsvessel=.827/.624,chamber=1.); eff=dict(A=.91,B=.13,C=.79,D=.57); H5='/media/ucla/work/ntof_pass2/holistic5/ref5c/sim/ion_'; H6='/media/ucla/work/ntof_pass2/holistic6/ref6a/sim/bd_'; O=[];SB=0
for src,c in [('AC',k) for k in F]+[('BD',k) for k in FB]:
    b=sorted(f[:-6] for f in glob.glob((H5 if src=='AC' else H6)+c+'_*_n.txt')); w0=(F if src=='AC' else FB)[c]*CW[c]
    xx,jj,n=sim(b)
    if src=='AC': dd,_=S.read(b); q=S.twoarm(dd); q=q[(q.arm1+q.arm2==5)&(q.arm1>1)].reset_index(drop=True); zz=S.smear(q,'cos',0.,rep=20); ww=q.h.to_numpy()[zz.k]*w0/n*zz.w; SB+=ww[(zz.sb&(zz.open>150)).to_numpy()].sum()
    O.append(jj.assign(w=w0/n*np.where(jj.tr2,.5,1),cls=c)); O.append(xx.assign(w=w0/n,cls=c,lab='trg'+xx.A))
o=pd.concat(O); o['n']=o.w/SB*275.9*[eff[l[3] if l[:3]=='trg' else l[0]]/eff['A']/eff['C'] for l in o.lab]
R['cnt']=[FR*o.n[(o.lab==l)&(o.c>=lo)&(o.c<hi)].sum()/nt for l,lo,hi,nt in zip(R.lab,R.lo,R.hi,R.nt)]; R['ratio_caps']=R.d/R.s; R['ratio_all']=R.d/(R.s+R.cnt); R['e']=np.hypot(R.ed/R.d,R.ns**-.5)*R.ratio_all
os.chdir(HOME); R.to_csv('walls2.csv',index=False); print(R.round(5).to_string())
for lo,hi in C:
    q=R[(R.lo==lo)&(R.hi==hi)]
    for nm,k in (('all',q.lab!=''),('no B',~q.lab.str.contains('B'))): z=q[k]; es=(z.ns*(z.nt*z.s/z.ns.clip(lower=1))**2).sum()**.5; dd=(z.on-z.off).sum(); print(lo,hi,nm,'data %.0f+-%.0f capsule %.0f+-%.0f counters %.0f ratio %.2f / with counters %.2f'%(dd,z.on.sum()**.5,(z.nt*z.s).sum(),es,(z.nt*z.cnt).sum(),dd/(z.nt*z.s).sum(),dd/(z.nt*(z.s+z.cnt)).sum()))
B=[12,18,25,35,50,70,100,150,1e9]; q=w[(w.l.abs()<6)&(w.mv>12)]; print('data mV',np.histogram(q.mv,B)[0].tolist())

m=j; q0=w[(w.l.abs()<6)]
for thr in (12,):
    print('by class of counters (all c):',(FR*o.n[~o.lab.str.startswith('trg')].groupby(o.cls).sum()).round(0).to_dict()); print('counter triggers with track expected per own trigger seen: ',{a:round(FR*o.n[o.lab=='trg'+a].sum()/(t.arm1==a).sum(),4) for a in 'ABCD'}); print('rows',o[~o.lab.str.startswith('trg')].groupby('cls').size().to_dict())
