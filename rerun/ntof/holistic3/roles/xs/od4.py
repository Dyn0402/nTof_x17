"""od4.py -- outside diameter of the capsule from four photos: widths read from prof4.png / cap_prof.png, camera poses of ear2_room (three photos, solved there from other points than the capsule) and pose.py (one photo); capsule centre triangulated. -> od4.csv"""
import sys,json,numpy as np,pandas as pd; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ear2_room'); from photo import Cam,poses; import pose as Q; from scipy.spatial.transform import Rotation as Ro
P=poses(); wh=(3000,4000)
class My:
    def __init__(s,v): s.R=Ro.from_rotvec(v[:3]).as_matrix(); s.c=np.array(v[3:6])*1000; s.f=v[6]*Q.f0; s.w,s.h=wh
    ray=Cam.ray; __call__=Cam.__call__
C={n:Cam(P['0722_'+n],wh) for n in('081055216','081059546','081103294','081100684')}; C['081100684 own']=My(json.load(open('pose.json'))['EXIF +-2 %'])
# centre of the barrel (pixel), top of the neck where the tube leaves, nose, width of barrel, width of neck  [full-resolution px]
def back(n,t,s): 
    c,d={'081055216':((1042.08,2695.),(-.1259,-.9920)),'081059546':((1100.67,2751.42),(-.05844,-.99829)),'081103294':((1275.5,1927.5),(.1961,-.9806)),'081100684':((1508.,2475.),(.0349,-.9994))}[n]; d=np.array(d); return np.array(c)+t*d+s*np.array([-d[1],d[0]])
M={'081055216':dict(bar=back('081055216',-22,4),top=back('081055216',108,2),nose=back('081055216',-114,5),w=111.,neck=60.),'081059546':dict(bar=back('081059546',-20,8),top=back('081059546',88,3),nose=back('081059546',-90,9),w=91.,neck=45.),
   '081103294':dict(bar=back('081103294',0,-3),top=back('081103294',72,2),nose=back('081103294',-72,-13),w=86.,neck=48.),'081100684':dict(bar=back('081100684',-6,0),top=back('081100684',62,-3),nose=back('081100684',-75,0),w=83.,neck=40.)}
def tri(key,use):
    A,b=np.zeros((3,3)),np.zeros(3)
    for n in use: c=C[n]; d=c.ray(*M[n[:9]][key]); m=np.eye(3)-np.outer(d,d); A+=m; b+=m@c.c
    X=np.linalg.solve(A,b); return X,[float(np.hypot(*(c(X)[0][0]-M[n[:9]][key]))) for n in use for c in [C[n]]]
if __name__=='__main__':
    for use in(['081055216','081059546','081103294','081100684'],['081055216','081059546','081103294','081100684 own'],['081055216','081059546','081103294'],['081055216','081103294']):
        B,mb=tri('bar',use); T,mt=tri('top',use); N,mn=tri('nose',use); L=np.linalg.norm(T-N); ax=(T-N)/L; print('\nuse',use,'\n barrel',B.round(1),'miss px',np.round(mb,0),' top',T.round(1),np.round(mt,0),' nose',N.round(1),np.round(mn,0),' length %.1f'%L,' lean dx/dy %.3f dz/dy %.3f'%(ax[0]/ax[1],ax[2]/ax[1])); rows=[]
        for n in C:
            c=C[n]; z=c([B])[1][0]; k=c.f/z; zt=c([T-12*ax])[1][0]; vd=np.linalg.norm(B-c.c); m=M[n[:9]]; rows.append(dict(photo=n,f_over_EXIF=c.f/Q.f0,depth=z,px_mm=k,OD=m['w']/k*np.cos(np.arcsin(m['w']/k/2/vd)),neck=m['neck']/(c.f/zt)))
        R=pd.DataFrame(rows); print(R.round(3).to_string()); 
        if use[-1].endswith('own'): R.to_csv('od4.csv',index=False); z=R[R.photo!='081100684']; print('mean OD %.2f, scatter %.2f, mean of the mean %.2f; neck %.2f +- %.2f'%(z.OD.mean(),z.OD.std(),z.OD.std()/2,z.neck.mean(),z.neck.std()))
