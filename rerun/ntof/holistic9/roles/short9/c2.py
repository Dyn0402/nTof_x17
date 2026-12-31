"""c2.py -- short part and 28Al part: spectra (walls, bars, walls with a bar) and height distribution [mm] -> meas.npz ; 4 half-lives and with/without 18 min part as variants"""
from lib import *
z=np.load('pul.npz'); P=z['P']; win=P[:,0].astype(int); g=P[:,1].astype(int); E=P[:,2]; lr=P[:,3]; bar=P[:,4]; N=len(run)
med=np.array([np.median(lr[(g==k)&(E>.3)]) for k in range(16)]); SL=np.array([3.436,3.406,3.89,3.689, 3.0,2.05,1.85,2.05, 1.802,1.541,1.855,2.196, 1.858,1.887,1.955,2.629]); Y=(lr-med[g])/SL[g]*1000
eW=np.array([.2,.3,.4,.5,.6,.8,1,1.2,1.4,1.6,2,3,4]); eP=np.array([.5,.8,1,1.4,1.8,2.3,3,4.5,9]); eY=np.array([-400,-200,-140,-80,-30,30,80,140,200,400.])
Q=lambda m:np.bincount(win[m],minlength=N).astype(float)[OK]; G=run[OK]; R=dict(eW=eW,eP=eP,eY=eY)
for T,nm in((6.35,'6'),(8.4,'8'),(11.,'11')):
    X=np.stack([idx(h) for h in(HL['Li'],T,HL['Al'],HL['m18'],HL['Mn'])],1)[OK]
    def S(ys): r=[fit(y,X,G) for y in ys]; return np.array([[a[0][1],a[1][1],a[0][2],a[1][2]] for a in r])
    R['w'+nm]=S([Q((E>=a)&(E<b)) for a,b in zip(eW[:-1],eW[1:])]); R['c'+nm]=S([Q((E>=a)&(E<b)&(bar>.5)) for a,b in zip(eW[:-1],eW[1:])]); R['b'+nm]=S([Yb(a,b)[OK] for a,b in zip(eP[:-1],eP[1:])]); R['y'+nm]=S([Q((E>=.4)&(E<2)&(Y>=a)&(Y<b)) for a,b in zip(eY[:-1],eY[1:])])
    R['yl'+nm]=S([Q((E>=.4)&(E<2)&(g//4!=0)&(Y>=a)&(Y<b)) for a,b in zip(eY[:-1],eY[1:])])
np.savez('meas.npz',**R)
np.set_printoptions(linewidth=200,suppress=True)
for k in('w8','b8','c8','y8','yl8'): print(k,'short',R[k][:,0].round(0),'+-',R[k][:,1].round(0),'\n    28Al',R[k][:,2].round(0),'+-',R[k][:,3].round(0))
