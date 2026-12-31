import pandas as pd,numpy as np; pd.set_option('display.width',230); pd.set_option('display.max_columns',40)
d=pd.read_parquet('in.parquet'); d=d[d.good&d.tok&d.near&(d.vax<150)&~d.pair.isin(['AC','BD'])].drop_duplicates(['f','pid']); d['lab']=d.arm1+'>'+d.arm2
z=d[d.arm2=='D'].copy(); sg=np.where(z.arm1=='A',1,-1); z['zD']=z.p0_z2*sg; z['sl']=z.d_z2/z.d_x2*sg; z['off']=z.zD-z.sl*251-(-5.7)*sg
z['c']=pd.cut(z.off,[-400,-45,45,100,400],labels=['away','near','45-100','>100'])
q=['zD','sl','tanx2','q_rel2','q_total2','chi2dof_x2','chi2dof_y2','x_n_strips2','drift_len_mm2','x_n_candidates2','x_dchi22','mv2','pl2','pl1','mv1','late','ms','t_arr_ns2','open','s','t','x_tan_err2','tany2','Vy','gt1']
for l in ('A>D','C>D'): print(l,z[z.lab==l].c.value_counts().to_dict()); print(z[z.lab==l].groupby('c',observed=True)[[c for c in q if c in z]].median(numeric_only=True).round(2).T.to_string())
f=z[(z.off>45)]; print(f[['lab','zD','sl','off','q_rel2','chi2dof_x2','x_n_strips2','x_n_candidates2','drift_len_mm2','mv2','pl2','late','g2','open']].astype({'q_rel2':float}).round(2).sort_values(['lab','off']).to_string(index=False))
