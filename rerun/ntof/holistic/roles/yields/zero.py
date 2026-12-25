"""zero.py -- triggers in zero-proton windows inside beam runs against the time since the last proton pulse"""
from lib import *
G=[];
for f in sorted(glob.glob(D+'coinc/zero_*.npz')):
    r=int(f[-10:-4]); z=np.load(f); P=z['P']; pb,pt,pq=z['pk_BunchNumber'],z['pk_psTime']/1e9,z['pk_PulseIntensity']; o=np.argsort(pb); pb,pt,pq=pb[o],pt[o],pq[o]
    if len(P)==0: continue
    dt=[peak(P['dt'][(P['arm']==a)&(P['p']>60)&(P['w']>=WT[a])]) if ((P['arm']==a)&(P['p']>60)&(P['w']>=WT[a])).sum()>40 else [36.5,31.3,33.8,31.4][a] for a in range(4)]
    T=trig(P,dt=[36.5,31.3,33.8,31.4]); on=pq>1e11; lt=pt[on]; lq=pq[on]/7e12; o=np.argsort(lt); lt,lq=lt[o],lq[o]
    for b in z['bunches']:
        i=np.searchsorted(pb,b); t=pt[i]; j=np.searchsorted(lt,t)-1
        n=(T['b']==b).sum(); m=((T['b']==b)&(T['p']>1.6*PT[T['a'].astype(int)])).sum() if n else 0
        past=np.exp(-(t-lt[:j+1])/1.2117); G.append((r,b,t-lt[j] if j>=0 else np.nan,(lq[:j+1]*past).sum(),n,(lq[:j+1]*np.exp(-(t-lt[:j+1])/10.29)).sum(),(lq[:j+1]*np.exp(-(t-lt[:j+1])/194.)).sum(),m))
G=np.array(G); np.save(D+'zero.npy',G)
if __name__=='__main__':
    bad=G[:,4]>10; print('windows',len(G),'with a stray flash (>10 triggers)',bad.sum(), 'gaps',np.percentile(G[:,2][~np.isnan(G[:,2])],[0,1,10,50,90]).round(2)); H=G[~bad&~np.isnan(G[:,2])]
    for lo,hi in((0,1.3),(1.3,2.5),(2.5,3.7),(3.7,5),(5,8),(8,15),(15,40),(40,120),(120,1e9)):
        q=H[(H[:,2]>=lo)&(H[:,2]<hi)]; w=.08*len(q)
        if len(q): print(f'{lo:5.1f}-{hi:6.1f} s windows {len(q)} rate {q[:,4].sum()/w:.2f} +- {q[:,4].sum()**.5/w:.2f} Hz  mean 8Li index {q[:,3].mean():.3f}  28Al index {q[:,6].mean():.1f}')
    from scipy.optimize import minimize
    for k,n in((3,'8Li (1.21 s)'),(5,'16N (10.3 s)'),(6,'28Al (194 s)')):
        x=H[:,k]; y=H[:,4]; X=np.stack([np.ones(len(x)),x],1)*.08; b=np.array([23.5,0.]); 
        for _ in range(20): mu=np.maximum(X@b,.2); C=np.linalg.inv((X/mu[:,None]).T@X); b=C@((X/mu[:,None]).T@y)
        print(n,'rate = %.2f+-%.2f + (%.3f+-%.3f) Hz per nominal pulse just after it'%(b[0],C[0,0]**.5,b[1],C[1,1]**.5),'index spread',x.std().round(2))
