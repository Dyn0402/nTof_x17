"""simlib.py -- one row per (event, arm) of a Geant4 run: the hardest e+- that crosses >= 20 mm of the drift gap with |tan| < .5 in both views, with trigger and wall flags of the arm (scint_cal: resolution, edges in mV; the largest bar). arms D B A C = 0 1 2 3."""
import glob,os,numpy as np,pandas as pd; import scint_cal_snap as SC   # snapshot of ntof_calorimetry/scint_cal.py, commit d789fb4c (tube law); old curve: X17_SCINT_CAL=old
H='/media/ucla/work/ntof_pass2/holistic4/pairs2/'; L='DBAC'; WY=12.           # wall signal of the second arm, mV (pairs.py WMIN)
def nev(b):
    if os.path.exists(b+'_n.txt'): return int(open(b+'_n.txt').read())
    return int(open(b+'_skim.csv').read().split()[-1].split(',')[0])
def read(bases,seed=1,scale=1.,minw=20):
    O=[];N=0
    for i,b in enumerate(bases):
        N+=nev(b); A=pd.read_parquet(b+'_arms.parquet',columns=['event','arm','g0','g1','g2','g3','pL','pR','plas_max']); t=pd.read_parquet(b+'_tracks.parquet',columns=['event','arm','track','particle','ke','gx','gy','gz','px','py','pz','w_lo','w_hi','tu','tv','own_p','own_w','op'])
        t=t[(t.w_hi-t.w_lo>=minw)&(t.tu.abs()<.5)&(t.tv.abs()<.5)].sort_values('ke',ascending=False).drop_duplicates(['event','arm']); o=[]
        for a in range(4):
            z=A[A.arm==a]
            if len(z)==0: continue
            rng=np.random.default_rng([seed,a,i]); tr,p,w=SC.triggers(z[['pL','pR']].to_numpy(float)*scale,z[['g0','g1','g2','g3']].to_numpy(float),L[a],rng,**({} if SC.RESPONSE=='old' else dict(period='prod'))); o.append(pd.DataFrame(dict(event=z.event.to_numpy(),arm=a,tr=np.asarray(tr),wall=w.max(1)>WY,plas=z.plas_max.to_numpy())))
        o=pd.concat(o).merge(t,on=['event','arm'],how='left'); o['trk']=o.ke.notna(); o['run']=i
        if os.path.exists(b+'_w.parquet'): o=o.merge(pd.read_parquet(b+'_w.parquet'),on='event',how='left')
        else: o['wt']=1.
        O.append(o)
    d=pd.concat(O,ignore_index=True); d['id']=d.run.astype('int64')*10**8+d.event; return d,N
def runs(pat): return sorted(f[:-6] for f in glob.glob(H+'sim/'+pat+'_n.txt'))
def twoarm(d):
    """ordered pairs: arm 1 has the trigger and a track, arm 2 a track and a wall signal"""
    x=d[d.tr&d.trk]; y=d[d.trk&d.wall]; j=x.merge(y,on='id',suffixes=('1','2')); j=j[j.arm1!=j.arm2].reset_index(drop=True); j['h']=np.where(j.tr2,.5,1.); return j   # h: an event with both triggers appears twice, the data once
CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX)
RES={a:np.load(H+f'cache/cosres_{a}.npz') for a in 'AC'}
def err(tan,arm,rng,kind,s):
    """angle errors in the two views [tan]: kind 'cos' = muon residuals of the beam-off lines of A or C (B, D: those of C scaled to 70/95 and 40 mrad), drawn from muons in the same bin of |tan|, plus a Gaussian s; kind 'gauss' = Gaussian s only"""
    n=len(tan); g=rng.normal(size=(n,2))*s
    if kind=='gauss': return g
    q=RES['A' if arm=='A' else 'C']; r,t=q['r'],np.abs(q['t']).max(1); E=[.12,.22,.33]; bt=np.digitize(t,E); b=np.digitize(np.abs(tan).max(1),E); e=np.zeros((n,2))
    for k in range(4): m=b==k; c=np.flatnonzero(bt==k); e[m]=r[rng.choice(c,m.sum())]
    f=dict(A=(1,1),C=(1,1),D=(2.2,1.9),B=(3.9,4.6))[arm]; core=np.abs(e).max(1)<.0875; e[core]*=np.array(f); return e+g
def lines(P1,D1,P2,D2):
    w=P1-P2; b=(D1*D2).sum(1); d=(D1*w).sum(1); e=(D2*w).sum(1); den=np.maximum(1-b*b,1e-9); s=(b*e-d)/den; t=(e-b*d)/den; Q1=P1+s[:,None]*D1; Q2=P2+t[:,None]*D2; return np.linalg.norm(Q1-Q2,axis=1),(Q1+Q2)/2,b
def smear(j,kind='cos',s=0.,rep=20,seed=1,names=None,cap=CAP):
    """smeared opening angle and region flags. names = letters whose angle errors are used (default: the arm itself)"""
    rng=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[]
    for i in '12':
        a=j['arm'+i].to_numpy()[k]; nm=np.array(list(L))[a] if names is None else np.full(len(k),names[int(i)-1]); P=j[[f'g{q}{i}' for q in 'xyz']].to_numpy(float)[k]; v=j[[f'p{q}{i}' for q in 'xyz']].to_numpy(float)[k]
        z=np.isin(a,(2,3)); w=np.where(z,v[:,2],v[:,0]); h=np.where(z,v[:,0],v[:,2])/w; y=v[:,1]/w; T=np.stack([h,y],1); e=np.zeros_like(T)
        for l in np.unique(nm): m=nm==l; e[m]=err(T[m],l,rng,kind,s)
        T=T+e; sg=np.where(np.where(z,P[:,2],P[:,0])>0,1.,-1.); d=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1)*sg[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]
    doca,V,c=lines(*X); v=V-cap; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); b=(doca<20)&(np.abs(v[:,1])<45); return pd.DataFrame(dict(open=np.degrees(np.arccos(np.clip(c,-1,1))),sig=b&(vax<20),sb=b&(vax>30)&(vax<60),k=k,w=1./rep))
