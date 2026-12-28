from meas import *
import rsolve,runpy
from scipy.optimize import least_squares
t=np.linspace(0,2*np.pi,181)
def fit(C,hp=150):
    y0=-1510+hp
    def sil(v,y):
        X=np.c_[v[0]+v[2]*np.cos(t),0*t+y,v[1]+v[2]*np.sin(t)]; return C(X)[0]
    def res(v):
        b=sil(v,y0); T=sil(v,y0+v[3]); return [b[:,0].min()-559,b[:,0].max()-680,T[:,0].min()-550.5,T[:,0].max()-674.5,b[:,1].max()-659,T[b[:,0].argmin(),1]-553]
    s=least_squares(res,[1200,3550,300,420],x_scale=[100,100,30,30]); return s.x,s.fun
n='0515_081914503'; g=runpy.run_path(f'clicks/{n}.py'); w=photo.small(n).size
C=cam(n)
for hp in (140,150,160): v,f=fit(C,hp); print('pallet',hp,'x z r H',np.round(v),'res px',np.round(f,1))
print('E wall foot (690,613):',np.round(hit(C,(690,613),'y',-1510)),' pallet feet R',np.round(hit(C,(686,676),'y',-1510)),' L',np.round(hit(C,(533,687),'y',-1510)))
B=[p for p in g['pts'] if p[5]=='base']; col=[l for l in g['lns'] if 'NE' in l[8]]; A=[p for p in g['pts'] if p[5]!='base']
for nm,p,l in (('col+base+wall',B,g['lns']),('chamber+col',A,col),('chamber+base',g['pts'],[])):
    q=rsolve.run(n,p,l,g['c0'],g['look'],verb=0,**g['kw']); C2=photo.Cam(q,w); v,f=fit(C2); print('==',nm,np.round(v),'wall z',np.round(hit(C2,(690,613),'y',-1510)[2]), 'cyl face',np.round(hit(C2,(362.5,754),'y',-1510)),np.round(hit(C2,(512,742),'y',-1510)))
