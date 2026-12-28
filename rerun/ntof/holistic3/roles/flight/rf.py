"""rf.py -- cross sections (G4NDL 4.7.1), length spread p(d|E) from the FLUKA dump (d = v*t - y), prediction of a dip or peak"""
import numpy as np,zlib,os
G='/home/dylan/Software/geant4/install/share/Geant4/data/G4NDL4.7.1/';H=os.path.dirname(os.path.abspath(__file__));c=299.792458;mn=939.56542e6
def xs(kind,name):
    b=open(G+f'{kind}/CrossSection/{name}.z','rb').read()
    try: s=zlib.decompress(b)
    except zlib.error: s=zlib.decompress(b[4:])
    w=s.split()
    for i in range(12):
        try:
            n=int(w[i]); a=np.array(w[i+1:i+1+2*n],float)
            if n>50 and len(a)==2*n and (np.diff(a[::2])>=0).all(): return a[::2],a[1::2]
        except ValueError: pass
    raise ValueError(w[:12])
def tot(name): (e1,s1),(e2,s2)=xs('Elastic',name),xs('Capture',name); return lambda E:np.interp(E,e1,s1)+np.interp(E,e2,s2)
def vel(E): g=1+E/mn; return c*np.sqrt(1-1/g**2)          # m/us
def Ev(v): return mn*(1/np.sqrt(1-(v/c)**2)-1)
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('vx','<f4'),('vy','<f4'),('vz','<f4'),('E','<f4'),('t','<f4'),('w','<f4'),('ij','i1'),('pad','V3')])
_d=np.fromfile(H+'/ps/EAR2.bin',DT);_d=_d[(_d['ij']==8)&(np.hypot(_d['x']+10.8,_d['z']-9.86)<16)];_E=_d['E'].astype(float)*1e9;_a=vel(_E)*_d['t']*1e6-_d['y']/100
def pd_(E0,f=1.5,lo=-.36,hi=2.5,db=.02):
    q=(_E>E0/f)&(_E<E0*f);h,e=np.histogram(_a[q],np.arange(lo,hi+db/2,db),weights=_d['w'][q]);return (e[1:]+e[:-1])/2,h/h.sum(),q.sum()
def fold(t,H,E0,fun,t0=0.,**k):
    """mean over d of fun(E) at time t (us since the gamma flash at the detector); light travel H/c added"""
    d,p,_=pd_(E0,**k); r=(t[-1]/t[0])**(1/(len(t)-1)); S=8; o=0          # average over the time bin (8 sub-points)
    for f in (np.arange(S)+.5)/S-.5: T=t*r**f+t0+H/c; o=o+(p[:,None]*fun(Ev(np.minimum((H+d)[:,None]/T[None],.999*c)))).sum(0)/S
    return o
