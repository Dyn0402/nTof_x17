"""pose.py: camera poses of the four July photos from the 12+12 flange bolts; rod vertical above its bolt -> height, size and offset of the B4C disc.
World (mm): X right in photo (= -x hall), Y down in photo (= -z hall), H up from the flange face. axis = centre of the bolt circles."""
import json,sys,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
L=json.load(open('ell.json')); s=1/1.9
off={'180727866':(850,1600),'180726382':(700,1700),'180724002':(750,1950),'180729209':(850,1550)}
O={'180727866':{1:(892,325),2:(1213,460),4:(1490,1070),5:(1365,1392),6:(1097,1613),7:(752,1672),8:(425,1552),9:(203,1280),10:(147,932),11:(275,610)},
'180726382':{1:(823,205),2:(1155,303),3:(1387,542),4:(1479,872),5:(1385,1198),6:(1141,1443),7:(803,1542),8:(462,1460),9:(212,1210),10:(121,870),11:(223,532)},
'180724002':{1:(593,195),2:(937,197),3:(1228,365),4:(1403,658),5:(1407,1002),6:(1238,1307),7:(933,1487),8:(580,1500),9:(275,1325),10:(100,1020),11:(105,668)},
'180729209':{1:(932,265),2:(1246,402),4:(1546,997),5:(1426,1322),6:(1165,1550),7:(825,1621),8:(492,1512),9:(265,1250),10:(200,905),11:(318,577)}}
I={'180727866':{11:(505,773),10:(437,962),9:(465,1160),8:(593,1318),7:(783,1390),6:(983,1353)},'180726382':{11:(473,678),10:(421,872),9:(468,1065),8:(612,1207),7:(808,1262)},
'180724002':{11:(382,742),10:(383,943),9:(484,1118),8:(660,1217),7:(863,1215)},'180729209':{11:(550,735),10:(490,922),9:(524,1122),8:(657,1273),7:(848,1340),6:(1047,1295)}}
N={'180727866':(510,275),'180726382':(431,266),'180724002':(257,388),'180729209':(538,216)}   # end of the rod in the strip nut
W={'180727866':(870,475),'180726382':(808,433),'180724002':(665,447),'180729209':(899,405)}   # screw in the washer
K=list(O); xy=lambda k,p:np.array([off[k][0]+p[0]*s,off[k][1]+p[1]*s])
def proj(q,f,X): # q: rotvec(3), camera pos(3); camera looks down
    c=R.from_rotvec(q[:3]).apply(np.atleast_2d(X)-q[3:6]); return f*c[:,:2]/c[:,2:]+np.array([1500,2000])
def ang(n,p0): return p0+np.radians(30*(n-1))
def run(PCD=260.,hb=10.,hin=17.,f0=2800.,sf=60.,rodtop=6.,tilt=False,ks=K,fixh=None,fixD=None):
    ks=list(ks)
    def unpack(p):
        g=p[:12]; return g,p[12:].reshape(len(ks),6)
    def res(p,full=False):
        g,Q=unpack(p); f,p0,ri,pi,h,dx,dz,dr,ho,wx,wz,lean=g; r=[]; D={}
        foot=ri*np.array([np.cos(ang(12,pi)),np.sin(ang(12,pi))])
        for k,q in zip(ks,Q):
            n=list(O[k]); X=np.array([[PCD/2*np.cos(ang(i,p0)),PCD/2*np.sin(ang(i,p0)),hb] for i in n]); a=proj(q,f,X)-np.array([xy(k,O[k][i]) for i in n])
            n=list(I[k]); X=np.array([[ri*np.cos(ang(i,pi)),ri*np.sin(ang(i,pi)),hin+(0 if i==9 else 6)] for i in n]); b=proj(q,f,X)-np.array([xy(k,I[k][i]) for i in n])
            c=proj(q,f,[*foot,h+rodtop])[0]-xy(k,N[k]); w=proj(q,f,[wx,wz,h+rodtop+2])[0]-xy(k,W[k])
            # disc top edge: compare as mean radius + centre through 60 points
            t=np.linspace(0,2*np.pi,36,endpoint=False); E=proj(q,f,np.c_[dx+dr*np.cos(t),dz+dr*np.sin(t),np.full(36,h+4.)]); e=np.array(L[k]['disc']['q']); ce=E.mean(0); re=np.hypot(*(E-ce).T).mean()
            r+=[a.ravel()/1.5,b.ravel()/1.5,c/3.,w/3.,(ce-e[:2])/1.5,[(re-(e[2]+e[3])/2)/1.5]]; D[k]=(a,b,c,w,ce-e[:2])
        r+=[[(f-f0)/sf,ho*0,0 if fixh is None else (h-fixh)/.1,lean]]; r+=[[0 if fixD is None else (2*dr-fixD)/.05]]
        return (np.concatenate(r),D) if full else np.concatenate(r)
    Q0=[]
    for k in ks:
        P=np.array([xy(k,v) for v in O[k].values()]); c=P.mean(0); Z=f0*PCD/2/np.hypot(*(P-c).T).mean(); Q0+=[np.pi*0,0,0,-(c[0]-1500)*Z/f0,-(c[1]-2000)*Z/f0,Z]
    # camera looks down: rotation maps +H to -depth ; use base flip through world H -> -H
    p1=np.radians(-84); g0=[f0,p1,76.,p1,480,-0+20,0,32,0,-20,-50,0]
    return res,np.array([*g0,*Q0]),unpack
_proj=proj
def proj(q,f,X):
    X=np.atleast_2d(np.asarray(X,float)).copy(); X[:,2]*=-1; c=R.from_rotvec(q[:3]).apply(X-np.array([q[3],q[4],-q[5]])); return f*c[:,:2]/c[:,2:]+np.array([1500,2000])
def fit(v=True,**kw):
    res,p,un=run(**kw); best=None
    for h in (150,300,480,560):
        q=p.copy(); q[4]=h; o=least_squares(res,q,x_scale='jac',max_nfev=400)
        if best is None or o.cost<best.cost: best=o
    o=best; g,Q=un(o.x); C=np.linalg.pinv(o.jac.T@o.jac); sg=np.sqrt(np.diag(C))[:12]; dof=len(o.fun)-len(o.x)
    f,p0,ri,pi,h,dx,dz,dr,_,wx,wz,_=g; off_=np.hypot(dx,dz)
    if v: print(kw,'chi2 %.0f/%d f %.0f+-%.0f inner PCD %.1f h %.0f+-%.0f disc D %.1f+-%.1f centre hall x %.1f z %.1f (+-%.1f) offset %.1f ; foot x %.1f z %.1f washer x %.1f z %.1f cam H %s'%(2*o.cost,dof,f,sg[0],2*ri,h,sg[4],2*dr,2*sg[7],-dx,-dz,sg[5],off_,-ri*np.cos(ang(12,pi)),-ri*np.sin(ang(12,pi)),-wx,-wz,Q[:,5].round()))
    return o,g,Q,res
if __name__=='__main__':
    o,g,Q,res=fit()
    for k,d in res(o.x,True)[1].items(): print(k,'outer rms',d[0].std().round(2),'inner',d[1].std().round(2),'nut',d[2].round(1),'wash',d[3].round(1),'disc',d[4].round(1))
    for kw in (dict(f0=2773),dict(sf=1000),dict(f0=2700,sf=1),dict(f0=2900,sf=1),dict(PCD=263),dict(hin=12),dict(hin=25),dict(hb=5),*[dict(ks=[k]) for k in K],dict(fixh=284,sf=1000),dict(fixh=440),dict(fixh=530),dict(fixh=580)): fit(**kw)
