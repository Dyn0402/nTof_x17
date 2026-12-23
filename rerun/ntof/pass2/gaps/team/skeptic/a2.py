import numpy as np,extent as X
for p in 'xy':
    z=np.load(f'wf/bench_A{p}.npz');j=z['j'+p];i,C,S,cen=X.prep(z['W'],z['noise'],z['pos'],j);X.show(f'bench A{p}',j[i],C,S,True)
