"""prof12.py -- 12B atoms per 7e12 protons for the capsule profile measured by role ref3 (new/joint.npz), by part of the capsule. Straight neutrons along y, beam, flux and EAR1 scale as in xs/wrap.py (fold_own). -> prof_parts.csv, prof_var.csv"""
import sys,io,contextlib,json,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic3/xs/'; sys.path.insert(0,H); import os; os.chdir(H)
with contextlib.redirect_stdout(io.StringIO()): import wrap as w
os.chdir(H+'nosheet/fin'); GX,GZ,dens=w.GX,w.GZ,w.dens; K=w.AT*w.FOLD*w.F98; Z=np.load('/media/ucla/work/ntof_pass2/holistic3/ref3/new/joint.npz'); kn=np.r_[0,Z['kn'],Z['x'][5]]; Rm=np.r_[0,Z['x'][6:],1.6]
yA,rA=w.yA.copy(),w.rA.copy(); PARTS=('nose','barrel','shoulder','neck')
def outer(kind,scale=1.022,tip=5.5,t=.9):
    """outer radius against local height s (liner: -35 nose .. +51 valve). 'meas': ref3's profile, tip of the wrap `tip` mm in front of the liner's nose"""
    if kind=='meas': return kn*scale-35-tip,Rm*scale
    return yA,np.where(rA>0,rA+t,0)
PUBL=11.3/10.6
def case_ab(D=25.4,ends='drawn',ls=1.,tip=5.5):
    """outer radius with a barrel of diameter D (|s| < 20 mm) and the ends as drawn or as on the May pictures (role ref3, scale 1.0; perhaps another piece)"""
    s=np.arange(-46,64,.1); o=outer('drawn') if ends=='drawn' else outer('meas',ls,tip); R=np.interp(s,*o,left=0,right=0); b=abs(s)<=20; R[b]=D/2
    if D/2>11.5 and ends=='drawn':                                            # layer runs out over 3 mm beyond the barrel
        k=(abs(s)>20)&(abs(s)<23); R[k]+=(D/2-11.5)*(23-abs(s[k]))/3
    return s,R
def capsule(O,off=(10.9,7.),liner=1.,wall=.6,ax=-.049,az=.159,wid=1.,dy=.5,dL=.175,att=True,rho=lambda s:1.):
    """fibre path averaged over the beam (mm of 1.55 g/cm3 CFRP) for nose (s<-20), barrel (-20..20), shoulder (20..35), neck (>35)"""
    so,ro=O; n=(1+ax*ax+az*az)**.5; D0=[dens(19.475+dL+q,off,wid,0.) for q in(-.05,.05)]; T=np.ones_like(GX); tot=np.zeros(4)
    for y in np.arange(-52,68,dy):
        s=(ax*GX+y+az*GZ)/n; r=np.sqrt(np.maximum(GX**2+y*y+GZ**2-s*s,0)); R=np.interp(s,so,ro,left=-9,right=-9); ra=liner*np.interp(s,yA,rA,left=-9,right=-9); ra=np.where(s>51,1.6,ra); al=(r<ra)&(s<=51); m=(r>=ra)&(r<R)
        q=np.clip((y+50)/100,0,1); f=((1-q)*D0[0]+q*D0[1])*m*(T if att else 1)*rho(s)*.16*dy; p=np.digitize(s,(-20,20,35)); tot+=np.bincount(p.ravel(),f.ravel(),4)
        if att: he=(r<ra-wall)&(s<21); T=T*np.exp(-dy/10*(m*.0862+(al&~he)*.0753+he*.0075))
    return tot
def volume(O,liner=1.):
    s=np.arange(-52,70,.02); R=np.interp(s,*O,left=0,right=0); ra=liner*np.interp(s,yA,rA,left=0,right=0); ra=np.where(s>51,np.minimum(1.6,R),ra); v=np.pi*np.maximum(R**2-ra**2,0)*.02/1e3; return np.bincount(np.digitize(s,(-20,20,35)),v,4)
if __name__=='__main__':
    rows=[]
    P0=lambda t:(yA,np.where(rA>0,rA*PUBL+t,0))
    C={'(c) drawn, 0.9 mm':(outer('drawn'),1.,.6),'(a) barrel 25.4, drawn ends':(case_ab(),1.,.6),'(a) barrel 24.8':(case_ab(24.8),1.,.6),'(a) barrel 26.0':(case_ab(26.),1.,.6),'(b) barrel 25.4, May ends':(case_ab(25.4,'may'),1.,.6),'(b) barrel 24.8':(case_ab(24.8,'may'),1.,.6),'(b) barrel 26.0':(case_ab(26.,'may'),1.,.6),'(b) tip 3 mm in front':(case_ab(25.4,'may',tip=3.),1.,.6),'(b) tip 8 mm in front':(case_ab(25.4,'may',tip=8.),1.,.6),
       '(d) published, 25.0 mm, 0.5 Al + 1.2 fibre':(P0(1.2),PUBL,.5),'May piece alone':(outer('meas',1.),1.,.6),'uniform 1.8 mm':(outer('drawn',t=1.8),1.,.6)}
    for k,(O,l,wl) in C.items():
        c=capsule(O,liner=l,wall=wl)*K; v=volume(O,l); rows.append(dict(case=k,**{'N_'+p:x for p,x in zip(PARTS,c)},N=c.sum(),**{'cm3_'+p:x for p,x in zip(PARTS,v)},cm3=v.sum(),mass_g=v.sum()*1.55,N_per_g=c.sum()/v.sum()/1.55))
    R=pd.DataFrame(rows); R.to_csv('prof_parts.csv',index=False); print(R.round(2).to_string())
