import numpy as np,pandas as pd,sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('gains_c.csv').set_index(['per','bar']).H
for r,p in((224345,'none'),(224347,'none'),(224353,'none'),(224450,'B4C'),(224452,'B4C')):
    if not os.path.exists(f'r_{r}.npz'): continue
    z=np.load(f'r_{r}.npz'); TE,AE=z['TE'],z['AE']; i,j=np.searchsorted(TE,[1.0079,19.9]); o=[]
    for b in ll.BARS:
        h=np.r_[0,np.cumsum(z['H_'+b][i:j].sum(0))]; o.append([np.diff(np.interp(ll.mv(np.array(w),G[p,b]*P.k[b],P.c[b]*G[p,b]),AE,h))[0]/z['Q_'+b[0]] for w in((1,1.75),(3,7))])
    print(r,p,'Q',z['Q_A'].round(0),np.array(o).T.round(1),np.array(o).sum(0).round(1))
