import numpy as np, gaslib as G
from scipy.optimize import minimize_scalar
print('water grid',G.W); V=np.array([200,300,400,500,600,700,800.])
for w in (.55,.7,.85):
    F=lambda V,w,ge,gc=26.5:gc/G.v(V/ge*10,w)*1e3
    TF=F(V,w,26.5); r=minimize_scalar(lambda q:abs(F(700,q,29.5)-F(700,w,26.5)),bounds=(0,1.6),method='bounded'); TL=F(V,r.x,29.5)
    print(f'w_foil {w} w_lost {r.x:.3f}  T_foil',TF.round(0),' T_lost/T_foil',(TL/TF).round(3))
