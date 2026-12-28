from marex10 import *
for f in (2800,3145,3500):
    for n in Q:
        X=np.array([(P3[k][0],220,P3[k][1]) for k in Q[n]],float); u=np.array(list(Q[n].values()),float); g=lambda x:(pr(x,f,X)-u).ravel()
        r=least_squares(g,[-np.pi/2,0,0,0,1300,0],loss='soft_l1',f_scale=4,x_scale=[.05]*3+[20]*3); print(f,n,r.x[3:].round(),{k:v.round().astype(int).tolist() for k,v in zip(Q[n],g(r.x).reshape(-1,2))})
