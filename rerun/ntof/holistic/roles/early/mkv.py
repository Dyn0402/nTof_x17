import numpy as np,csv
rng=np.random.default_rng(3); R=[]; n=20000
def add(k,x,y,z): R.extend([k,f'{a:.3f}',f'{b:.3f}',f'{c:.3f}'] for a,b,c in zip(x,y,z))
ph=rng.uniform(0,2*np.pi,n); add('Src_cap',-12+13.5*np.cos(ph),-35+rng.uniform(-45,45,n),-6+13.5*np.sin(ph))
for k,y0 in(('Src_up',300),('Src_down',-300)): add(k,-6+20*np.cos(ph),y0+rng.uniform(-50,50,n),-6+20*np.sin(ph))
r=rng.uniform(60,150,n); add('Src_near',-6+r*np.cos(ph),-35+rng.uniform(-150,150,n),-6+r*np.sin(ph))
open('vtx3.csv','w').write(open('vtx2.csv').read().rstrip()+'\n'+'\n'.join(','.join(r) for r in R)+'\n')
