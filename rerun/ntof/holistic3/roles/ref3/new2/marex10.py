"""10 July object: two camera poses from the ends of the four aluminium frame bars (top faces, y=220), triangulated centre, diameter if spherical."""
import sys; sys.path.insert(0,'new')
import numpy as np,glob
from scipy.optimize import least_squares
from PIL import Image,ImageOps
from pose import pr,ray
import pose
P3={'Bto':(-239.1,-235.75),'Bti':(-209.1,-235.75),'Bbi':(-209.1,204.25),'Bbo':(-239.1,204.25),'Clo':(-202.7,-239.6),'Cli':(-202.7,-209.6),'Cro':(237.3,-239.6),'Cri':(237.3,-209.6),'Dti':(209.1,-204.5),'Dto':(239.1,-204.5),'Dbi':(209.1,235.5),'Dbo':(239.1,235.5),'Ali':(-236.35,209.6),'Alo':(-236.35,239.6),'Ari':(203.65,209.6),'Aro':(203.65,239.6)}
Q={'225':{'Bto':(658,1368),'Bti':(742,1397),'Bbi':(668,2522),'Bbo':(572,2522),'Clo':(760,1367),'Cli':(757,1444),'Cro':(1826,1495),'Cri':(1823,1580),'Dti':(1762,1585),'Dto':(1845,1588),'Dbi':(1730,2592),'Dbo':(1795,2597),'Ari':(1713,2536),'Aro':(1708,2620),'Ali':(585,2540),'Alo':(580,2620)},
 '228':{'Bto':(435,1525),'Bti':(528,1525),'Bbi':(784,2768),'Bbo':(703,2782),'Cli':(556,1592),'Cro':(1777,1285),'Cri':(1795,1382),'Dti':(1718,1400),'Dbi':(1948,2587),'Dbo':(2030,2565),'Ali':(713,2797),'Alo':(720,2882)}}
O={'225':(1190+(1207-1220)*320/480,2085+(717-730)*320/480,123*320/480),'228':(1275+(1695-1710)*320/480,2040+(825-730)*320/480,134*320/480)}
def go(f,rng=None):
    C={};R={}
    for n in Q:
        X=np.array([(P3[k][0],220,P3[k][1]) for k in Q[n]],float); u=np.array(list(Q[n].values()),float)+(0 if rng is None else rng.normal(0,4,(len(Q[n]),2)))
        r0=least_squares(lambda x:(pr(x,f,X)-u).ravel(),[-np.pi/2,0,0,0,1300,0],loss='soft_l1',f_scale=4,x_scale=[.05]*3+[20]*3); C[n]=r0.x; R[n]=np.sqrt((r0.fun**2).mean())
    a,b='225','228'; da,db=ray(C[a],f,O[a][:2])[0],ray(C[b],f,O[b][:2])[0]; A=np.c_[da,-db]; t=np.linalg.lstsq(A,C[b][3:]-C[a][3:],rcond=None)[0]; pa=C[a][3:]+t[0]*da; pb=C[b][3:]+t[1]*db
    return C,R,(pa+pb)/2,np.linalg.norm(pa-pb),[O[n][2]*tt/f for n,tt in ((a,t[0]),(b,t[1]))],t
if __name__=="__main__":
  for f in (3050,3145,3240):
      C,R,p,m,D,t=go(f); print(f,'rms',R,'centre xyz',p.round(1),'miss',round(m,1),'diam',np.round(D,1),'dist',t.round(),'cams',[C[n][3:].round().tolist() for n in C])
if __name__=="__main__":
  rng=np.random.default_rng(0); S=[go(3145,rng) for _ in range(40)]; print('boot D',np.mean([s[4] for s in S],0).round(1),np.std([s[4] for s in S],0).round(1),'centre',np.mean([s[2] for s in S],0).round(),np.std([s[2] for s in S],0).round())
