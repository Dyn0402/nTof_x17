import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore'); from step30 import P,L
rng=np.random.default_rng(3)
b=lambda x,y:np.std([np.median(rng.choice(x,len(x)))-np.median(rng.choice(y,len(y))) for _ in range(300)])
for h in (0,1):
    x,y=(np.log(T[(T.par==h)&(T.ms>=30)].q_rel.dropna().to_numpy()) for T in (L,P)); print(('even','odd')[h],'ln q_rel live - pass2, >= 30 ms:',round(np.median(x)-np.median(y),4),'+-',round(b(x,y),4),'(upper bound of the error: the tracks are common)')
from step30 import pairs
p,l=(T[T.ms>=30] for T in (P,L)); kp=set(map(tuple,p[pairs].astype(str).values)); kl=set(map(tuple,l[pairs].astype(str).values)); r=len(l)/len(p); print('rate live/pass2 >= 30 ms',len(l),len(p),round(r,4),'+-',round(np.sqrt(len(kp^kl))/len(p),4))
p,l=(T[(T.ms>=24)&(T.ms<30)] for T in (P,L)); print('24-30',len(l)/len(p))
s=L[L.ms>=30]; ok=(np.abs(np.log(s.x_q_sum/s.y_q_sum)+.07)<1.2)&(s[['x_n_strips','y_n_strips']].max(axis=1)<=60); print('shape cut keeps after 30 ms',ok.mean().round(4),'+-',round(np.sqrt(ok.mean()*(1-ok.mean())/len(ok)),4))
