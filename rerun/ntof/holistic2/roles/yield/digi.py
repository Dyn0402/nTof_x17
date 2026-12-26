"""digi.py -- cross sections digitised from the vector figures of arXiv:1604.05749 (Figs. 1, 4, 11), axes from the tick marks; check: TALYS-1.6 int sigma/E dE to 200 MeV must be 35.68 mb, tables 2/3 -> xs/digi.npz"""
from svgpaths import *
def ticks(Q,x0,y0,lo,hi):
    """y ticks on the left frame, x ticks on the bottom frame: (pos, length)"""
    yt=sorted({(round(q[0,1],2),round(np.ptp(q[:,0]),1)) for c,f,q in Q if len(q)==2 and abs(q[:,0].min()-x0)<.2 and np.ptp(q[:,1])<.05 and 1<np.ptp(q[:,0])<15 and lo<q[0,1]<hi}); return yt
def xticks(Q,x0,x1,yb): return sorted({(round(q[0,0],2),round(np.ptp(q[:,1]),1)) for c,f,q in Q if len(q)==2 and np.ptp(q[:,0])<.05 and abs(q[:,1].max()-yb)<.2 and 1<np.ptp(q[:,1])<15 and x0-1<q[0,0]<x1+1})
def cum(E,s,lo=13.6,hi=1e9): g=np.geomspace(max(lo,E[0]),min(hi,E[-1]),20001); return np.trapezoid(np.interp(g,E,s),np.log(g))
if __name__=='__main__':
    for p,x0,x1,y0,y1 in((3,339.1,534.4,599.5,713.1),(7,339.1,534.4,102.4,216.2),(12,339.1,534.4,599.6,713.5)):
        Q=paths(f'lit/p{p}.svg'); print(p,'y',[t for t in ticks(Q,x0,0,y0-1,y1+1)]); print('  x',xticks(Q,x0,x1,y1))
    Q3,Q7,Q12=[paths(f'lit/p{p}.svg') for p in(3,7,12)]; C={}
    lx=lambda x,a,va,b,vb:np.exp(np.log(va)+(x-a)/(b-a)*np.log(vb/va))
    f1=lambda q:(lx(q[:,0],382.08,20.,512.05,100.),(713.11-q[:,1])/14.947*10)
    for i,n in((607,'TENDL-2009'),(645,'TENDL-2010'),(646,'fig1_blue'),(667,'fig1_black')): C[n]=f1(Q3[i][2])
    f4=lambda q:(lx(q[:,0],339.12,10.,404.18,100.),lx(q[:,1],178.27,1.,140.32,10.))
    for n,a,b in(('G4-Binary',926,944),('G4-Bertini',1060,1078),('G4-INCL',1078,1097),('G4-QGS',1097,1116),('G4-HP',1116,1117)): C[n]=f4(np.concatenate([Q7[i][2] for i in range(a,b)]))
    f11=lambda q:((q[:,0]-339.12)/(534.37-339.12)*200,lx(q[:,1],660.54,1.,634.07,10.))
    C['TALYS-1.6']=f11(Q12[1918][2]); C['TENDL-2009b']=f11(Q12[1917][2])
    o={}
    for n,(E,s) in C.items():
        k=np.argsort(E,kind='stable'); E,s=E[k],s[k]; s=np.where(s<.0105 if n.startswith(('TALYS','TENDL-2009b')) else (s<.101 if n.startswith('G4') else s<0),0,s); o[n+'_E']=E; o[n+'_s']=s
        print(f'{n:12s} E {E[0]:.1f}-{E[-1]:.0f}  peak {s.max():.1f} at {E[s.argmax()]:.1f}   int sigma/E dE to 100: {cum(E,s,hi=100):.2f}  200: {cum(E,s,hi=200):.2f}  10 GeV: {cum(E,s,hi=1e4):.2f}')
    np.savez('xs/digi.npz',**o)
