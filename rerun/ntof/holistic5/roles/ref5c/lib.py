import numpy as np,pandas as pd; P='/media/ucla/work/ntof_pass2/holistic4/pairs2/pts_'; r=np.random.default_rng(77)
for n,h in (('plastic',150),('wall',250),('liquid',None),('lsvessel',None)):
    d=pd.read_csv(P+n+'.csv')
    if h: d['y_mm']=r.uniform(-h,h,len(d))      # box bars: any height is inside the same bar
    else: w=np.exp(-.005*d.y_mm); d=d.iloc[r.choice(len(d),200000,p=w/w.sum())]
    d.to_csv(f'flat_{n}.csv',index=False); print(n,len(d),np.histogram(d.y_mm,8)[0])
