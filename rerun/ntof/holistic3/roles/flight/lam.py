"""lam.py -- effective time-of-flight length minus height above the target centre, from the phase-4 FLUKA dumps: d = v*t - y (t = time at the exit face, y = its height)"""
import numpy as np
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('vx','<f4'),('vy','<f4'),('vz','<f4'),('E','<f4'),('t','<f4'),('w','<f4'),('ij','i1'),('pad','V3')])
import os;d=np.fromfile('dump.raw',DT,count=os.path.getsize('dump.raw')//40);d=d[d['ij']==8];print(len(d),'y',np.percentile(d['y'],[0,5,50,95,100]),'t',np.percentile(d['t'],[1,50,99]),'E',np.percentile(d['E']*1e9,[1,50,99]))
m=.939565;E=d['E'].astype(float);g=1+E/m;v=2.99792458e10*np.sqrt(1-1/g**2);ct=np.sqrt(d['vx']**2+d['vz']**2+0.);cv=d['vy']/np.sqrt(d['vx']**2+d['vy']**2+d['vz']**2)
r=np.hypot(d['x']+10.8,d['z']-9.86)
print('tunit guess: v*t[s] cm med at 5 eV:',np.median((v*d['t'])[(E>4e-9)&(E<6e-9)]))
for lab,sel in(('all',np.ones(len(d),bool)),('r<16 angle<5deg',(r<16)&(cv>np.cos(np.radians(5)))),('r<16 angle<15',(r<16)&(cv>np.cos(np.radians(15))))):
    print(lab,sel.sum())
    for lo,hi in((.01,.1),(.5,3),(3,10),(10,50),(50,150),(150,500),(200,500),(500,1500),(4e3,8e3),(2e4,5e4)):
        q=sel&(E>lo*1e-9)&(E<hi*1e-9)
        if q.sum()<50: continue
        a=(v*d['t']-d['y'])[q];o=np.argsort(a);c=np.cumsum(d['w'][q][o]);a=a[o];p=lambda f:a[np.searchsorted(c,f*c[-1])]
        h,e=np.histogram(a,np.arange(-60,200,3),weights=d['w'][q][o]);print(f'  {lo}-{hi} eV n={q.sum()} mode {e[h.argmax()]+1.5:.0f}  16/50/84 {p(.16):.1f} {p(.5):.1f} {p(.84):.1f} mean(<200) {np.average(a[a<200]):.1f} cm')
