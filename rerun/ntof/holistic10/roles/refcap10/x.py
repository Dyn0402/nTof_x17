import numpy as np,pandas as pd
C='room10/cache/'
for f in('new_3He_141','new_none_171','new_E_3He_24','new_E_none_42'):
    x=np.load(C+f+'.npz'); t=x['t']/1e6; m=(t>1.008)&(t<20)&(x['kind']!=3); h=((x['p']>3)&(x['p']<7)).sum(1)
    d=pd.DataFrame(dict(lo=x['lo'][m],w=(x['w']*h)[m],kind=x['kind'][m],al=np.where(x['Z'][m]==13,'Al',np.where(x['Z'][m]==1,'H','o')),reg=x['reg'][m]))
    print(f,d.groupby('kind').w.sum().round(1).to_dict()); print(d.pivot_table(index='lo',columns='al',values='w',aggfunc='sum').round(1)); print(d.pivot_table(index='reg',columns='al',values='w',aggfunc='sum').round(1))
