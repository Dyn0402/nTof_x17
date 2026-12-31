import pandas as pd,numpy as np,sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); import ana
E=lambda t:.5*1.674927e-27*(19.65/(t*1e-3))**2/1.602177e-19
for t in('w_base','w_s20','w_nowin'):
    if not os.path.exists(f'out/{t}_tally.csv.gz'): continue
    d=pd.read_csv(f'out/{t}_tally.csv.gz'); q=d[(d.kind==2)&(d.name=='He3Gas')]; W=ana.npulse(.005,.035)/1e5; o=[]
    for b in range(32,35):
        lo,hi=1e-3*10**((b-1)/8),1e-3*10**(b/8); N=q[q.tb==b].n.sum(); D=ana.npulse(E(hi),E(lo)); o.append(f'{lo:.1f}-{hi:.1f} ms {N*W/D:.3f}+-{N**.5*W/D:.3f}')
    print(t,f'{q.n.sum()/1e5:.4f}',o)
