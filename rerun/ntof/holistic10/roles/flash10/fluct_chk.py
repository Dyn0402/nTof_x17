"""fluct_chk.py -- what the fluctuation of run_6 allows. Missing factor = p (more particles) * y (more charge per particle) * s (charge scale too high); rel. variance ~ y/p in units of the simulated one. Chamber A, no target. Also: is the simulated deposit spectrum dominated by few records, and what does a cap on the largest deposits do. Toy: does the local/far split keep the variance of local deposits."""
import numpy as np, json
z=np.load('fluct_sim.npz'); s,v,c,B=z['s'],z['v'],z['c'],z['B']; rs=((v+c)/s**2)[0]; bs=((B[:,1]+B[:,2])/B[:,0]**2)[:,0]
D=dict(total=(.0108,.0005),local=(.0056,.0004)); rng=np.random.default_rng(2); n=40000; M=21.0/ (s[0]/1e6); O={}
for k,(m,e) in D.items():
    r=(m+e*rng.standard_normal(n))/rng.choice(bs,n)   # y/p
    print(k,'data/sim variance %.2f (%.2f-%.2f)'%tuple(np.percentile(r,[50,16,84]))); O[k]=np.percentile(r,[50,16,84]).tolist()
    for sc in(1,1.35,2): p=np.sqrt(M/sc/r); y=np.sqrt(M/sc*r); print('   scale too high by',sc,': particles x %.2f (%.2f-%.2f), charge per particle x %.2f (%.2f-%.2f)'%(*np.percentile(p,[50,16,84]),*np.percentile(y,[50,16,84])),' effective deposit %.0fe3 e = %.1f MeV'%(m*21e6/sc/1e3,m*21e6/sc*26e-6)); 
print('missing factor A',M,'sim effective deposit [e3]',(v[0]/s[0]/1e3).round(1),'MeV',(v[0]/s[0]*26e-6).round(2)); json.dump(O,open('fluct_chk.json','w'))
# toy: N independent deposits, each a cluster of width L strips at a random place, share of the variance that the split calls local
for L in(20,60,150,300):
    X=np.zeros((4000,512)); N=90
    for i in range(4000):
        a=rng.uniform(-L,512,rng.poisson(N)).astype(int); 
        for q in a: X[i,max(q,0):max(min(q+L,512),0)]+=1
    X/=X.mean(0); X-=X.mean(0); C=X.T@X/len(X); i,j=np.indices(C.shape); f=C[abs(i-j)>200].mean(); print('toy width',L,'strips: total %.4f local part %.2f'%(C.mean(),(C-f).mean()/C.mean()))
