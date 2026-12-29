"""h4f.py -- cancel fit without bar C1, per arm, and pure 12B above 8 MeV without C1; halves"""
import h4b; from h4b import *
D0=B.data; OF=B.OFF.copy(); L0=h4b.LL.copy(); Z0=h4b.Zr.copy(); H_=B.H.copy()
def sub(bars):
    k=np.zeros(8); k[bars]=1; B.data=lambda **q:D0(**{**q,'bars':bars}); B.OFF[:]=OF*k[:,None]; h4b.LL[:]=L0*k[None,:,None,None,None,None]; h4b.Zr[:]=Z0*k[:,None]
A8=dict(A=4.10,B=2.04,C=3.08,D=2.02)
for lab,b,a8,ea in(('all',list(range(8)),11.3,1.6),('no C1',[0,1,2,3,5,6,7],9.76,1.5),('A',[0,1],4.1,.7),('B',[2,3],2.04,.6),('C',[4,5],3.08,.62),('D',[6,7],2.02,.64)):
    sub(b); show(lab+' cancel',a8=a8,ea=ea); show(lab+' cancel d=0',a8=a8,ea=ea,sd=1e-3); show(lab+' pure >8',E=(8.,13.),tail=False,a8=a8,ea=ea)
