import pandas as pd,numpy as np,dat; pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
from cls2 import cl
d=pd.read_parquet('dcls.parquet'); R=pd.read_parquet('cls_mod.parquet'); B=[-400,-150,-100,-60,-45,-20,0,20,45,60,100,150,400]
for P in ('AD','CD'):
    O={}
    for n,z in (('seen',d),('model',R)):
        z=z[(z.pair==P)&(z.vax<150)]; k,dd,pp=cl(z,0)
        for tr in 'xD': m=(z.t=='D')==(tr=='D'); O[n,'D line',"D trig" if tr=='D' else 'D second']=z.w[m].groupby(pd.cut(dd[m],B),observed=False).sum(); O[n,'partner line',"D trig" if tr=='D' else 'D second']=z.w[m].groupby(pd.cut(pp[m],B),observed=False).sum()
    print(P); print(pd.DataFrame(O).round(1).sort_index(axis=1,level=[1,2]).T.to_string())
z=d[d.pair.str.contains('D')&(d.vax<150)].copy(); k,dd,pp=cl(z,0); z['k']=k; z['dd']=dd; T=z.t=='D'
for c in ('x_local','y_local','tanx','q_rel','t_arr_ns','t_arr_err_ns','b_quality','x_t0'): z['D_'+c]=np.where(T,z[c+'1'],z[c+'2'])
z['far']=(z.k=='only D')&(z.vax>60); q=z[~z.far]; f=z[z.far]
for c in ('D_x_local','D_y_local','D_tanx','D_q_rel','D_t_arr_err_ns','D_x_t0','ms','run'): print(c,'far only-D',np.nanpercentile(f[c].astype(float),[10,25,50,75,90]).round(2),'rest',np.nanpercentile(q[c].astype(float),[10,25,50,75,90]).round(2))
print(pd.crosstab(z.pair,z.far)); print('far by x',pd.crosstab(pd.cut(z.D_x_local,[-250,-150,-100,-50,0,50,100,150,250]),[z.pair,z.far]).to_string()); print(f.D_b_quality.value_counts(),q.D_b_quality.value_counts())
