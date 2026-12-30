"""joint.py <map> -- joint fit of capsule pose and beam: 12B tracks (emulator of pose.py), arm rates, x of the capture tracks (capx.py), with the photo of the pipe as a variant. Derived: aluminium captures of the slow beam / captrk's Geant4 (own ray trace, full pose), with toys from the covariance. -> joint_<map>.csv"""
import sys,os,pickle; ME='/media/ucla/work/ntof_pass2/holistic6/ref6b/'; sys.path.insert(0,ME); nm=sys.argv[1]; ANG={'id':'id','turned':'0','t180':'180'}[nm]
s=open(ME+'pose.py').read().split("f=ME+f'cache")[0]; sys.argv=['x',nm,{'id':'id','turned':'0','t180':'180'}[nm],'31']; exec(s); from scipy.optimize import least_squares; import ray; from shift import turn
Z=dict(np.load(ME+f'cache/emu_{nm}.npz')); dat=pickle.load(open('cache/dat.pkl','rb')); RT=Rate(); f1,s1=M@CF,M@CS
W=ray.W; aa,bb=(ray.XN,ray.ZN) if ANG=='id' else turn(ray.XN,ray.ZN,float(ANG))   # about the pipe axis, chamber frame
def cap(q,wid=1.):
    """captures (mean aluminium path of the slow beam, mm), mean x and mean z of the captures"""
    xc,zc,ax,az,bx,bz=q; g=np.arange(-20,20.1,.8); GX,GZ=np.meshgrid(g,g,indexing='ij'); a=np.array([ax,1,az]); a=a/np.linalg.norm(a); T=np.zeros(GX.shape); dead=np.zeros(GX.shape,bool)
    for t in np.arange(-40,56,.5): w=GX*a[0]+t*a[1]+GZ*a[2]; r=np.sqrt(np.maximum(GX**2+t*t+GZ**2-w*w,0)); A=r<np.interp(w,ray.ZA,ray.RA,-1,-1); G_=r<np.interp(w,ray.ZG,ray.RG,-1,-1); dead|=G_; T+=(A&~dead)*.5
    X=bx+aa-xc; Z_=bz+bb-zc; v=W*ray.RG_((g,g),T,bounds_error=False,fill_value=0.)(np.c_[X,Z_]); return v.sum()/W.sum(),(v*X).sum()/v.sum()+xc,(v*Z_).sum()/v.sum()+zc
_s=(ANG,aa,bb); aa,bb=ray.XN,ray.ZN; P0=(-15.2,-8.1,-.02,.111,-4.3,-1.1); ref=cap(P0); ANG,aa,bb=_s; print('captrk ray',ref,'births in Geant4 -11.59')
DX=dict(A=(-11.02-.50,.55),C=(-11.42+.88,.39)); OF=dict(A=-11.76-ref[1],C=-11.55-ref[1])      # data (12B crossing of redo/posecheck + capx), Geant4 crossing - ray mean
def fit(use=('t','r','x'),wid=1.,arms='ACDB',start=(-15,-9,-.04,.14)):
    L={}
    for a in arms: j='ACDB'.index(a); e2=dat[a][:,1]**2+Z['E'][j]**2+Z['S'][j]**2; k=np.isfinite(e2)&(HH<20); V=np.diag(np.where(k,e2,1.))+cov(np.zeros(11),a); L[a]=(j,k,np.linalg.inv(np.linalg.cholesky(V[np.ix_(k,k)])))
    s0=np.array([1,1,.03,.03,1.5,1.5]); Vx=np.diag([DX[a][1]**2+.5**2 for a in 'AC'])+.5**2; Wx=np.linalg.inv(np.linalg.cholesky(Vx)); ch={}
    def res(u,full=False):
        q=u*s0; b=basis(np.r_[q,wid])[0]; p=(q[0],q[1],q[2],q[3],q[0]+q[4],q[1]+q[5]); r=[]
        for a,(j,k,w) in L.items(): r.append(w@((Z['K'][j]@b)-dat[a][:,0])[k])
        if 'r' in use: RT.wid=wid; r.append(RT(p))
        if 'x' in use: m=cap(p,wid); r.append(Wx@np.array([m[1]+OF[a]-DX[a][0] for a in 'AC']))
        if 'p' in use: r.append([(p[4]-.7)/5.,(p[5]+16)/8.])
        if full: ch.update(tracks=sum((x**2).sum() for x in r[:len(L)]),rest=[round(float((np.asarray(x)**2).sum()),1) for x in r[len(L):]])
        return np.concatenate(r)
    best=None
    for d in ((8,3),(5,5),(11,7)):
        o=least_squares(res,np.r_[start,d]/s0,bounds=(LO[:6]/s0,HI[:6]/s0),diff_step=.02); best=o if best is None or o.cost<best.cost else best
    o=best; res(o.x,True); C=np.linalg.pinv(o.jac.T@o.jac)*np.outer(s0,s0); q=o.x*s0; pp=lambda q:(q[0],q[1],q[2],q[3],q[0]+q[4],q[1]+q[5]); m=cap(pp(q)); r=np.random.default_rng(1); t=np.array([cap(pp(np.clip(v,LO[:6],HI[:6])))[0] for v in r.multivariate_normal(q,C,300)])/ref[0]
    e=np.sqrt(np.diag(C)); return dict(map=nm,use='+'.join(use),arms=arms,wid=wid,chi2=2*o.cost,ndf=len(o.fun)-6,chi_tracks=ch['tracks'],rest=str(ch['rest']),slow_dx=q[4]+s1[0],e_dx=e[4],slow_dz=q[5]+s1[1],e_dz=e[5],pipe_x=q[0]+q[4],pipe_z=q[1]+q[5],slow_x=q[0]+q[4]+s1[0],slow_z=q[1]+q[5]+s1[1],xc=q[0],zc=q[1],ax=q[2],az=q[3],R=m[0]/ref[0],R16=np.quantile(t,.16),R50=np.median(t),R84=np.quantile(t,.84),lnerr=np.log(t).std(),capx=m[1],capz=m[2])
O=[]
for u,w,ar in ((('t',),1.,'ACDB'),(('t','r'),1.,'ACDB'),(('t','r','x'),1.,'ACDB'),(('t','r','x','p'),1.,'ACDB'),(('t','r','x'),1.,'ACD'),(('t','r','x'),.9,'ACDB'),(('t','r','x'),1.1,'ACDB')): O.append(fit(u,w,ar))
O=pd.DataFrame(O); O.to_csv(ME+f'joint_{nm}.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(O.drop(columns=['map','ndf','R50']).round(3).to_string())
