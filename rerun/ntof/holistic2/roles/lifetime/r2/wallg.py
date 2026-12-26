"""wallg.py -- wall amplitude of triggers 8.5-13 MeV (12B and cosmics only) in time slices; cosmics subtracted with the beam-off spectrum; common stretch of the 12B wall spectrum against 42-79 ms -> wallg.csv"""
from base import *; import glob
Q=[]
for f in sorted(glob.glob('../ev/2*.npz')):
    z=np.load(f)
    if 'T' in z.files and int(f[-10:-4]) in RUN: t=z['T']; Q.append(t[(t['ctl']==0)&(t['E']>8.5)&(t['E']<13)&(t['t']>16)&(t['t']<79)][['t','a','W']])
Q=np.concatenate(Q); u=zo[(zo.E>8.5)&(zo.E<13)]; A_=(u.i//2).to_numpy(); Wz=u.W.to_numpy(); nb=NB.sum(); SL=[16,20,25,32,42,79]; print('beam-off events',len(u)); R=[]
for sc in(1.,1.05,.95):
    out=[]
    for a,b in zip(SL[:-2],SL[1:-1]):
        r=[]
        for A in range(4):
            m=np.median(Q['W'][(Q['a']==A)&(Q['t']<42)]); e=np.geomspace(.4*m,4*m,25); c=np.histogram(Wz[A_==A],e)[0]/TOFF*nb*1e-3*sc; ec=np.sqrt(np.histogram(Wz[A_==A],e)[0])/TOFF*nb*1e-3
            h=lambda x,y:np.histogram(Q['W'][(Q['a']==A)&(Q['t']>=x)&(Q['t']<y)],e)[0].astype(float)
            n,l=h(a,b),h(42,79); s=n-c*(b-a); ref=l-c*37; k=s.sum()/ref.sum(); v=n+k*k*l+(ec*(b-a-k*37))**2; v=np.maximum(v,4.); f=ref*k; d=np.gradient(f)/np.log(e[1]/e[0]); X=np.c_[f,-d]/np.sqrt(v)[:,None]; C=np.linalg.inv(X.T@X); p=C@X.T@(s/np.sqrt(v)); r.append((p[1],C[1,1]**.5))
        r=np.array(r); w=1/r[:,1]**2; g=(r[:,0]*w).sum()/w.sum(); out.append(f'{a}-{b}: {100*g:+.1f}+-{100*w.sum()**-.5:.1f} (chi2 {(((r[:,0]-g)/r[:,1])**2).sum():.1f}/3)'); R.append(dict(cos=sc,t0=a,t1=b,drift=100*g,err=100*w.sum()**-.5))
    print('cosmics x',sc,' '.join(out))
pd.DataFrame(R).to_csv('wallg.csv',index=False)
