"""tail2.py -- exponent d from early times, main-sample energy windows, closure toys of tail.py -> tail2.csv"""
import tail; from tail import *; setE(corrected(None)); rng=np.random.default_rng(7)
print('-- d from 16 ms with prior 1 (lifetime free)'); 
for t in((10,79),(12,79),(14,79),(16,79),(18,79)): go(f'{t}',t=t,sd=1.)
# d with the lifetime fixed at 29.0/29.6: ratio of main and low captures at 16-26 ms
o=go('base'); 
for E in((3.3,4.5),(3.3,5.1),(4.1,7.5),(5.1,7.5),(3.3,6.5)): go(f'main {E}',E=E)
for E in((4.1,7.5),(5.1,7.5)): go(f'main {E} from 16',E=E,t=(16,79))
# toys: truth = fitted model with tau 28.6 / 29.7 and d 0 / .1
T=o[3]; g=np.convolve(np.pad(o[2],2,mode='edge'),np.ones(5)/5,'valid'); tm=(T[1:]+T[:-1])/2; gs=np.where(tm<30,o[2],g); p=o[4]
for tt in(28.6,29.7):
    for dd in(0.,.1):
        q=[]
        for i in range(12):
            def toy(n,y):
                S=(n[tm>45].sum()-0)/1.; e=expo(T,tt); e=e/e[0]; n12=n[0]*.62; de=n12*e; m0=n; 
                fn=de+p[3]*(tm/20)**dd*gs*1.; rest=toy.cn; return rng.poisson(np.maximum(fn+rest,0)).astype(float)-toy.sub, rng.poisson(np.maximum(gs+toy.rat*de+toy.kl,0)).astype(float)
            d=data(); nb=d['nb']; toy.cn=OG[:,es(3.3,7.5)].sum()/TOFF*nb*1e-3+11.3*d['x8']+d['acc']+.7*d['x8']*.9*expo(T,257.2); toy.sub=.7*d['x8']*.9*expo(T,257.2)+d['acc']; y,ac,k,ek=low(range(8),(0,1),None,TOP); s=(TL[:-1:2]>=20-1e-6); ac=np.poly1d(np.polyfit(T[:-1],ac[s],3))(T[:-1]); toy.rat=[r for r in R if r['what']=='base'][0]['rat']; toy.kl=ac+k*nb*1e-3+11.3*(d['x8']-Zi*nb*1e-3)*toy.rat
            r=go('toy',toy=toy,q=True); q.append(r[:2])
        q=np.array(q); print(f'toys tau {tt} d {dd}: out {q[:,0].mean():.2f}+-{q[:,0].std()/12**.5:.2f} rms {q[:,0].std():.2f} err {q[:,1].mean():.2f}',flush=True)
pd.DataFrame([r for r in R if r['what']!='toy']).to_csv('tail2.csv',index=False)
