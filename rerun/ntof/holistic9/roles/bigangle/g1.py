import pandas as pd,numpy as np; pd.set_option('display.width',220); pd.set_option('display.max_columns',40)
d=pd.read_parquet('in.parquet'); d=d[~d.pair.isin(['AC','BD'])].drop_duplicates(['f','pid']); print(len(d),d.good.sum())
h=np.arange(-100,101,10)
for i,j in (('2','1'),('1','2')):   # i: grazed arm, other line j
    for g in (True,False):
        z=d[(d.good==g)&(d['gt'+i].abs()>1.5)&(d['lat'+i].abs()<190)&(d['gx'+i].abs()<40)]; 
        if len(z): print('grazed arm',i,'second track good' if g else 'not good',len(z),'height diff',np.histogram(z['gy'+i],h)[0]); print('    gx for |gy|<20',np.histogram(d[(d.good==g)&(d['gt'+i].abs()>1.5)&(d['gy'+i].abs()<20)]['gx'+i],h)[0])
d['z']=(d.gt2.abs()>1.5)&(d.gx2.abs()<40)&(d.gy2.abs()<25); d['lab']=d.arm1+'>'+d.arm2; q=d[d.z&d.good]; b=d[(d.gt2.abs()>1.5)&(d.gx2.abs()<40)&d.gy2.abs().between(50,100)&d.good]; print(pd.crosstab(q.lab,q.doca<20)); print('side gy 50-100',b.lab.value_counts().to_dict())
c=['late','q_rel2','q_total2','tanx2','gt2','tany2','gty2','chi2dof_x2','chi2dof_y2','x_n_strips2','y_n_strips2','x_w2','x_tan_err2','drift_len_mm2','mv2','pl2','pl1','ms','t_arr_ns2']
n=d[d.good&(d.vax<60)&(d.doca<20)]
print(pd.DataFrame({k:[*np.nanpercentile(q[c_:=k].astype(float),[16,50,84]).round(2),*np.nanpercentile(n[k].astype(float),[16,50,84]).round(2)] for k in c},index=['graze16','50','84','near16','50','84']).T.to_string())
print('corr measured tan2 with true slope',np.corrcoef(q[q.arm2!='B'].tanx2,q[q.arm2!='B'].gt2)[0,1]); print('x_f etc'); print(pd.crosstab(np.sign(q.gt2),pd.cut(q.tanx2,[-.5,-.2,0,.2,.5])))
