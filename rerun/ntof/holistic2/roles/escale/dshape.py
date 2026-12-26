"""dshape.py -- why the 12B fit of D is poor: (1) data/model of the joint fit, (2) data/model quantile ratio of the pulse height above 1.12 x edge for late tracks, per bar, in slices of time and of the wall group. Curves and resolution of the current scint_cal."""
import lmap as L; from lmap import *
for b in BARS:
    z=np.load(H+f'red/pull_r_even_{b}.npz'); m=(z['b12_0'][1:]+z['b12_0'][:-1])/2; d,e,f=z['b12_1'],z['b12_2'],z['b12_3']; E=S.energy(b,m) if hasattr(S,'energy') else m; bn=np.digitize(E,[3,4,5,6,7,8,9,10,12]); print(b,'data/model by E 3..12+',' '.join('%.2f+-%.2f'%(d[bn==k].sum()/f[bn==k].sum(),np.hypot.reduce(e[bn==k])/f[bn==k].sum()) for k in range(1,9) if f[bn==k].sum()>20))
print('quantiles of late tracks: data/model at 25 50 75 90 95 %')
for a in ARM:
    t=T[T.arm==a]; q=sm[sm[:,1]==inv_s[ARM.index(a)]]; rng=np.random.default_rng(3); Q=np.tile(q,(6,1)); ps=np.stack([S.smear_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((3,10))],1); ws=np.stack([S.smear_wall_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1); ew=np.array([S.edge(f'W{a}{g}') for g in(1,2,3,4)]); wo=ws>ew
    ed=t[['s0','s1','s2','s3']].to_numpy()>ew
    for b in(0,1):
        n=f'{a}{b+1}'; cut=1.12*S.edge(n); e=[S.edge(f'{a}1'),S.edge(f'{a}2')]; amp=t[f'p{b+1}'].to_numpy(); kd=(amp>cut)&(amp/e[b]>t[f'p{2-b}'].to_numpy()/e[1-b]); ks=(ps[:,b]>cut)&(ps[:,b]/e[b]>ps[:,1-b]/e[1-b]); q0=(25,50,75,90,95)
        P=lambda x,y:' '.join('%.3f'%v for v in np.percentile(x,q0)/np.percentile(y,q0)); print(n,'all',P(amp[kd],ps[ks&wo.any(1),b]),'| 26-34 ms',P(amp[kd&(t.ms<34)],ps[ks&wo.any(1),b]),'| >60 ms',P(amp[kd&(t.ms>60)],ps[ks&wo.any(1),b]))
        print('    by group',' | '.join(P(amp[kd&ed[:,g]],ps[ks&wo[:,g],b]) for g in range(4) if (ks&wo[:,g]).sum()>800))
