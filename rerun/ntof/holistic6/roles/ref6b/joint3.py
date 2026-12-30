"""joint.py <map> -- joint fit of capsule pose and beam: 12B tracks (emulator of pose.py), arm rates, x of the capture tracks (capx.py), with the photo of the pipe as a variant. Derived: aluminium captures of the slow beam / captrk's Geant4 (own ray trace, full pose), with toys from the covariance. -> joint_<map>.csv"""
import sys,os,pickle; ME='/media/ucla/work/ntof_pass2/holistic6/ref6b/'; sys.path.insert(0,ME); nm=sys.argv[1]; ANG={'id':'id','turned':'0','t180':'180'}[nm]
s=open(ME+'pose.py').read().split("f=ME+f'cache")[0]; sys.argv=['x',nm,{'id':'id','turned':'0','t180':'180'}[nm],'31']; exec(s); from scipy.optimize import least_squares; import ray; from shift import turn
Z=dict(np.load(ME+f'cache/emu_{nm}.npz')); dat=pickle.load(open('cache/dat.pkl','rb')); RT=Rate(); f1,s1=M@CF,M@CS
W=ray.W; aa,bb=(ray.XN,ray.ZN) if ANG=='id' else turn(ray.XN,ray.ZN,float(ANG))   # about the pipe axis, chamber frame
KF,KS,KREF=1.13,1.135,1.063; FAST=np.array([-3.18+(-3.46+3.18)*1.13,.22+(.17-.22)*1.13]); SHIFT=dict(real=np.array([-4.37+.51,.25-1.05]),L193=np.array([-3.46+.37,.17-.86])); SL=['real']
mcx,mcz=(W*aa).sum()/W.sum(),(W*bb).sum()/W.sum()
def cap(q,wid=1.,cen=None):
    """captures (mean aluminium path of the slow beam, mm), mean x and mean z of the captures"""
    xc,zc,ax,az,bx,bz=q; g=np.arange(-20,20.1,.8); GX,GZ=np.meshgrid(g,g,indexing='ij'); a=np.array([ax,1,az]); a=a/np.linalg.norm(a); T=np.zeros(GX.shape); dead=np.zeros(GX.shape,bool)
    for t in np.arange(-40,56,.5): w=GX*a[0]+t*a[1]+GZ*a[2]; r=np.sqrt(np.maximum(GX**2+t*t+GZ**2-w*w,0)); A=r<np.interp(w,ray.ZA,ray.RA,-1,-1); G_=r<np.interp(w,ray.ZG,ray.RG,-1,-1); dead|=G_; T+=(A&~dead)*.5
    cx,cz=(bx+mcx,bz+mcz) if cen is None else cen; X=cx+(aa-mcx)*wid-xc; Z_=cz+(bb-mcz)*wid-zc; v=W*ray.RG_((g,g),T,bounds_error=False,fill_value=0.)(np.c_[X,Z_]); return v.sum()/W.sum(),(v*X).sum()/v.sum()+xc,(v*Z_).sum()/v.sum()+zc
_s=(aa,bb,mcx,mcz); aa,bb=ray.XN,ray.ZN; mcx,mcz=(W*aa).sum()/W.sum(),(W*bb).sum()/W.sum(); P0=(-15.2,-8.1,-.02,.111,-4.3,-1.1); ref=cap(P0,KREF); aa,bb,mcx,mcz=_s
def slow(p,wid): f=np.array([-3.18+(-3.46+3.18)*wid,.22+(.17-.22)*wid]); return np.array(p[4:6])+M@(f-SHIFT[SL[0]])
def CAP(p,wid): return cap(p,wid*KS/KF,slow(p,wid))
print('captrk ray',ref,'births in Geant4 -11.59')
DX=dict(A=(-11.02-.50,.55),C=(-11.42+.88,.39)); OF=dict(A=-11.76-ref[1],C=-11.55-ref[1])      # data (12B crossing of redo/posecheck + capx), Geant4 crossing - ray mean
_w=F.wrap(); _s,_p,_q=[np.asarray(v,float) for v in _w]; M_id=np.eye(2); LX={}
def y12(p,wid,MM=None):
    global M; keep=M; M=M if MM is None else MM; xc,zc,ax,az,bx,bz=p; v=D(xc+_p+ax*_s-bx,zc+_q+az*_s-bz,wid).mean(); M=keep; return v
Y0=y12((-14.78,-9.51,-.0489,.1594,-14.78+10.03,-9.51+7.1),1.13,M_id)      # role xs, B2: measured / predicted .91 at this place
def fit(use=('t','r','x'),wid=1.,arms='ACDB',start=(-15,-9,-.04,.14)):
    L={}
    for a in arms: j='ACDB'.index(a); e2=dat[a][:,1]**2+Z['E'][j]**2+Z['S'][j]**2; k=np.isfinite(e2)&(HH<20); V=np.diag(np.where(k,e2,1.))+cov(np.zeros(11),a); L[a]=(j,k,np.linalg.inv(np.linalg.cholesky(V[np.ix_(k,k)])))
    s0=np.array([1,1,.03,.03,1.5,1.5]); Vx=np.diag([DX[a][1]**2+.5**2 for a in 'AC'])+.5**2; Wx=np.linalg.inv(np.linalg.cholesky(Vx)); ch={}
    def res(u,full=False):
        q=u*s0; b=basis(np.r_[q,wid])[0]; p=(q[0],q[1],q[2],q[3],q[0]+q[4],q[1]+q[5]); r=[]
        for a,(j,k,w) in L.items(): r.append(w@((Z['K'][j]@b)-dat[a][:,0])[k])
        if 'r' in use: RT.wid=wid; r.append(RT(p))
        if 'x' in use: m=CAP(p,wid); r.append(Wx@np.array([m[1]+OF[a]-DX[a][0] for a in 'AC']))
        if 'p' in use: r.append([(p[4]-.7)/5.,(p[5]+16)/8.])
        if 'y' in use: r.append([(np.log(y12(p,wid)/Y0)-np.log(.91))/.25])
        if full: ch.update(tracks=sum((x**2).sum() for x in r[:len(L)]),rest=[round(float((np.asarray(x)**2).sum()),1) for x in r[len(L):]])
        return np.concatenate(r)
    best=None
    for d in ((8,3),(5,5),(11,7)):
        o=least_squares(res,np.r_[start,d]/s0,bounds=(LO[:6]/s0,HI[:6]/s0),diff_step=.02); best=o if best is None or o.cost<best.cost else best
    o=best; res(o.x,True); C=np.linalg.pinv(o.jac.T@o.jac)*np.outer(s0,s0); q=o.x*s0; pp=lambda q:(q[0],q[1],q[2],q[3],q[0]+q[4],q[1]+q[5]); m=CAP(pp(q),wid); S_=slow(pp(q),wid); r=np.random.default_rng(1); t=np.array([CAP(pp(np.clip(v,LO[:6],HI[:6])),wid)[0] for v in r.multivariate_normal(q,C,300)])/ref[0]
    e=np.sqrt(np.diag(C)); return dict(map=nm,use='+'.join(use),arms=arms,wid=wid,chi2=2*o.cost,ndf=len(o.fun)-6,chi_tracks=ch['tracks'],rest=str(ch['rest']),slow_dx=S_[0]-q[0],e_dx=e[4],slow_dz=S_[1]-q[1],e_dz=e[5],pipe_x=q[0]+q[4],pipe_z=q[1]+q[5],slow_x=S_[0],slow_z=S_[1],xc=q[0],zc=q[1],ax=q[2],az=q[3],R=m[0]/ref[0],R16=np.quantile(t,.16),R50=np.median(t),R84=np.quantile(t,.84),lnerr=np.log(t).std(),y12=.91/(y12(pp(q),wid)/Y0),capx=m[1],capz=m[2])
O=[]
for u,w,ar in ((('t','r','x'),1.13,'ACDB'),(('t','r','x','y'),1.13,'ACDB'),(('t','y'),1.13,'ACDB'),(('t','r','x','y'),1.13,'ACD'),(('t','r','x','y'),1.08,'ACDB'),(('t','r','x','y'),1.18,'ACDB')): O.append(fit(u,w,ar))
O=pd.DataFrame(O); O.to_csv(ME+f'joint3_{nm}.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(O.drop(columns=['map','ndf','R50']).round(3).to_string())
