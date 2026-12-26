"""absorb.py -- share of the electrons that the capsule itself removes, per arm: same decay points with and without the capsule (moved 185 mm up). Plastic > E, wall > 0.3 MeV. -> absorb.csv"""
import numpy as np,pandas as pd
B='/media/dylan/data/x17/holistic2/yield/sim/'; O=[]
def rd(fs): x=[np.fromfile(B+f+'_light.f32','f4') for f in fs]; return np.concatenate([z[:len(z)//29*29].reshape(-1,29) for z in x]),sum(int(open(B+f+'_n.txt').read()) for f in fs)
a,n=rd(['c1','c2','c3','c4']); z,m=rd(['noabs'])
for e in(1.,2.,3.3,5.):
    for k,A in((2,'A'),(1,'B'),(3,'C'),(0,'D')): f=lambda x:((x[:,1]==k)&(x[:,[3,10]].max(1)>e)&(x[:,[17,20,23,26]].max(1)>.3)).sum(); u,v=f(a),f(z); O.append(dict(E=e,arm=A,with_caps=1e3*u/n,without=1e3*v/m,lost=1-u/n/(v/m),err=(u/n)/(v/m)*np.sqrt(1/u+1/v)))
O=pd.DataFrame(O); O.to_csv('absorb.csv',index=False); print(O.pivot(index='E',columns='arm',values='lost').round(3).to_string()); print(O.pivot(index='E',columns='arm',values='without').round(2).to_string()); print('err',O.groupby('E').err.mean().round(3).to_dict())
