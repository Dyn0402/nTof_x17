import pandas as pd,numpy as np,itertools,sys
from scipy.signal import lfilter
E=pd.read_parquet('env.parquet'); U=E.u.values; E['I']/=180.
def filt(tau,x=None): a=np.exp(-60/(tau*3600)); return lfilter([1-a],[1,-a],E.I.values if x is None else x)
TA=[.05,.1,.2,.35,.5,.75,1,1.5,2,3,4,6,8,12,16,24,36,48]; D={k:filt(k) for k in TA}
R=pd.read_csv('ser.csv'); R=R[(R.w==600)&(R.n>=60)]; R['r']=R['0.5']
def get(smp,a,runs=None):
    q=R[(R.smp==smp)&(R.arm==a)].sort_values('u'); return q
def X(q,cols,taus,a):
    L=[np.ones(len(q))]
    for c in cols: L.append(np.interp(q.u,U,E[c.replace('@',a)].values))
    for k in taus: L.append(-np.interp(q.u,U,D[k] if k in D else filt(k)))
    return np.array(L).T
def fit(q,A,rob=True):
    w=1/np.sqrt(q.e.values**2+.0**2); y=q.r.values; 
    for _ in range(3):
        c,*_=np.linalg.lstsq(A*w[:,None],y*w,rcond=None); z=(y-A@c); p=z*w; ok=np.abs(p)<5*max(1,1.4826*np.median(np.abs(p))); w=w*ok if rob else w
    return c,float(((z*w)**2).sum()),int((w>0).sum())
if __name__=='__main__':
    ENV={'none':[],'P':['P'],'P,To':['P','To'],'P,Tm2':['P','Tm2'],'P,To,Tm2,H':['P','To','Tm2','H'],'P,To,Tm2,H,v':['P','To','Tm2','H','v@']}
    for smp in ('off','on'):
        for a in 'ACD':
            q=get(smp,a); print('==',smp,a,len(q))
            for n,cols in ENV.items():
                c0,x0,m=fit(q,X(q,cols,[],a),False); b=[]
                for k in TA: c,x,_=fit(q,X(q,cols,[k],a),False); b.append((x,k,c))
                x,k,c=min(b,key=lambda z:z[0]); 
                b2=[]
                for k1,k2 in itertools.combinations(TA,2): c2,x2,_=fit(q,X(q,cols,[k1,k2],a),False); b2.append((x2,k1,k2,c2))
                x2,k1,k2,c2=min(b2,key=lambda z:z[0])
                print(f'{n:14s} dof {m} no dose {x0:.0f} | 1 tau {x:.0f} tau {k} A {c[-1]:.3f} env {np.round(c[1:-1],4)} | 2 tau {x2:.0f} {k1},{k2} A {c2[-2]:.3f} {c2[-1]:.3f}')
