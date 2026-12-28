"""mirror.py: joint fit of direct view (4 photos) + mirror image in window A (2 photos, curved foil, ray traced).
Rod free to lean. Unknown: height h, disc diameter D, foil bulge b, foil distance w. World as pose.py, window A at Y=-w."""
from pose import *
from pose import _proj
MO={'180727866':((500,100),1.25,{12:(820,1393),1:(1035,1415),11:(655,1312),10:(592,1178),9:(638,1035),8:(780,948),7:(967,913),6:(1168,945),5:(1328,1030),4:(1398,1165),3:(1375,1310)},
 {12:(893,1297),11:(803,1233),10:(768,1153),9:(788,1075),7:(985,990),6:(1100,1015),5:(1190,1070),4:(1228,1150),3:(1213,1230),2:(1135,1290),1:(1018,1308)},(813,505),(1034.5,445.7),(1115,418)),
'180724002':((300,800),1.5,{12:(625,1222),1:(885,1165),11:(405,1200),10:(272,1072),9:(272,908),8:(398,760),7:(605,650),6:(843,603),5:(1050,622),4:(1183,737),3:(1207,903)},
 {12:(668,1080),11:(540,1052),10:(468,980),9:(463,888),7:(650,727),6:(793,703),5:(915,722),4:(992,792),3:(1003,887),2:(940,978),1:(818,1050)},(280,325),(505,170),None)}
CO={k:v for k,v in {'180727866':[(205/.48,610/.48),(975/.48,635/.48),(205/.48,1390/.48),(975/.48,1385/.48)]}.items()}
YC=546.  # chamber centre above flange
def mpt(Pt,C,w,b,yc):
    """reflection points on foil Y=-(w-b*g(x)g(h)) (bulge towards the axis), Pt (n,3), C (3)"""
    n=len(Pt); x=(Pt[:,0]+C[0])/2; h=(Pt[:,2]+C[2])/2
    t=(np.abs(Pt[:,1]+w))/(np.abs(Pt[:,1]+w)+abs(C[1]+w)); x=Pt[:,0]+t*(C[0]-Pt[:,0]); h=Pt[:,2]+t*(C[2]-Pt[:,2])
    def S(x,h):
        u=np.clip((x)/201,-1.3,1.3); v=np.clip((h-yc)/201,-1.3,1.3); g=(1-u*u)*(1-v*v); Y=-(w-b*g); return np.stack([x,Y,h],1),(b*(-2*u/201)*(1-v*v)),(b*(1-u*u)*(-2*v/201))
    def grad(x,h):
        M,gx,gh=S(x,h); a=M-Pt; c=M-C; a=a/np.linalg.norm(a,axis=1)[:,None]; c=c/np.linalg.norm(c,axis=1)[:,None]; s_=a+c; return s_[:,0]+s_[:,1]*gx, s_[:,2]+s_[:,1]*gh
    for _ in range(12):
        g1,g2=grad(x,h); e=.05; a1,a2=grad(x+e,h); b1,b2=grad(x,h+e); A=(a1-g1)/e;B=(b1-g1)/e;Cc=(a2-g2)/e;Dd=(b2-g2)/e; det=A*Dd-B*Cc; dx=np.clip((Dd*g1-B*g2)/det,-60,60); dh=np.clip((-Cc*g1+A*g2)/det,-60,60); x=x-dx; h=h-dh
    return S(x,h)[0]
def fit2(D=None,lean_s=np.radians(1.),h0=(300,400,500),f0=2830.,sf=60.,hflange=546.,bmax=None,v=True,wins=1,tie=True):
    ks=K; ng=16
    def res(p,full=False):
        f,p0,ri,pi,h,dx,dz,dr,wx,wz,lx,ly,w,b,yc,_=p[:ng]; Q=p[ng:].reshape(4,6); r=[]; Dg={}
        A=lambda i,R0,ph,hh: np.array([R0*np.cos(ang(i,ph)),R0*np.sin(ang(i,ph)),hh]); foot=A(12,ri,pi,17); rt=lambda hh:np.array([foot[0]+lx*(hh-17),foot[1]+ly*(hh-17),hh])
        for k,q in zip(ks,Q):
            a=proj(q,f,np.array([A(i,130,p0,10) for i in O[k]]))-np.array([xy(k,c) for c in O[k].values()]); bb=proj(q,f,np.array([A(i,ri,pi,17+(0 if i==9 else 6)) for i in I[k]]))-np.array([xy(k,c) for c in I[k].values()])
            c=proj(q,f,rt(h+6))[0]-xy(k,N[k]); ww=proj(q,f,[wx,wz,h+8])[0]-xy(k,W[k]); t=np.linspace(0,2*np.pi,36,endpoint=False); E=proj(q,f,np.c_[dx+dr*np.cos(t),dz+dr*np.sin(t),np.full(36,h+3.)]); e=np.array(L[k]['disc']['q']); ce=E.mean(0); re=np.hypot(*(E-ce).T).mean()
            r+=[a.ravel()/1.5,bb.ravel()/1.5,c/2,ww/2,(ce-e[:2])/1.5,[(re-(e[2]+e[3])/2)/1.5]]
            if k in CO and tie: z=proj(q,f,np.array([[-w,-w,345],[w,-w,345],[-w,w,345],[w,w,345.]]))-np.array(CO[k]); r+=[z.ravel()/12]; Dg['corner']=z
            if k in MO and wins:
                (ox,oy),sc,mo,mi,nt,wt,bt=MO[k]; C=q[3:6]; P3=[A(i,130,p0,10) for i in mo]+[A(i,ri,pi,17+(0 if i in(3,4,5,9,12) else 6)) for i in mi]+[rt(h+6),np.array([wx,wz,h+10])]; o=[*mo.values(),*mi.values(),nt,wt]
                sg=np.r_[np.full(len(mo)+len(mi),4.),5.,5.]
                P3=np.array(P3); M=mpt(P3,C,w,b,yc); z=proj(q,f,M)-(np.array(o)/sc+np.array([ox,oy])); r.append((z/sg[:,None]).ravel()); Dg[k]=z
        r+=[[(f-f0)/sf,lx/lean_s,ly/lean_s,(w-204.5)/4,(yc-hflange)/8,(b-10)/10 ,0 if D is None else (2*dr-D)/.05]]; r=np.concatenate(r); return (r,Dg) if full else r
    best=None
    for h in h0:
        o1,g,Q,_=PRE[min(PRE,key=lambda z:abs(z-h))]; p1=g[1]
        # rotate gauge: foot direction such that window A is at Y=-w (photo up)
        p=np.r_[g[0],np.radians(-84),g[2],np.radians(-144+30),g[4],20,-0,g[7],0,-50,0,0,204.5,10,hflange,0,Q0c.ravel()]
        p[1]=PH[0]; p[3]=PH[1]
        o=least_squares(res,p,x_scale='jac',max_nfev=200)
        if best is None or o.cost<best.cost: best=o
    p=best.x; J=best.jac; C=np.linalg.pinv(J.T@J); s_=np.sqrt(np.abs(np.diag(C)))
    if v: print('D %s | chi2 %.0f/%d f %.0f h %.0f+-%.0f D %.1f+-%.1f centre hall x %.1f z %.1f (+-%.1f) offset %.1f lean %.1f %.1f deg w %.1f bulge %.1f yc %.0f camH %s'%(D,2*best.cost,len(best.fun)-len(p),p[0],p[4],s_[4],2*p[7],2*s_[7],-p[5],-p[6],s_[5],np.hypot(p[5],p[6]),np.degrees(p[10]),np.degrees(p[11]),p[12],p[13],p[14],p[ng:].reshape(4,6)[:,5].round()),flush=True)
    return best,res
# start values in the hall gauge
PRE={}
for hh in(300,400,500): PRE[hh]=fit(v=False,fixh=hh)
import math
def start():
    # planar start: camera above, rotation so that photo axes = world axes for 180727866; others follow from bolts
    b=O['180727866']; c=np.mean([xy('180727866',b[i]) for i in b],0); d=xy('180727866',b[4])-xy('180727866',b[10]); p0=math.atan2(d[1],d[0])-math.radians(90); 
    bi=I['180727866']; ci=c; d=xy('180727866',bi[7])-np.array([1277,2127.]); pi_=math.atan2(d[1],d[0])-math.radians(180); Q=[]
    for k in K:
        d2=xy(k,O[k][4])-xy(k,O[k][10]); th=math.atan2(d2[1],d2[0])-(p0+math.radians(90)); cc=np.array([(xy(k,O[k][i])+xy(k,O[k][i+6]))/2 for i in(1,2,4,5) if i in O[k] and i+6 in O[k]]).mean(0)
        u=-(cc-np.array([1500,2000]))*1050/2830; R2=np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]]); Q.append([0,0,th,*(R2@u),1050])
    return (p0,pi_),np.array(Q)
PH,Q0c=start()
if __name__=='__main__':
    o,res=fit2(); _,d=res(o.x,True)
    for k in d: print(k,d[k].round(0).tolist())
    fit2(lean_s=np.radians(5)); fit2(lean_s=np.radians(5),wins=0); fit2(lean_s=np.radians(.3)); fit2(sf=1000); fit2(tie=False)
    for D in (56,58,60,62,64,67,70,75.6,83,90.7): fit2(D=D)
    for D in (60,75.6,90.7): fit2(D=D,lean_s=np.radians(5))
