"""pileup.py -- the excess of pass-2 tracks of A at x = 0-25 mm, 5-6 ms, dedicated pulses: which strips, which runs, repeated positions, y and angle against parasitic tracks"""
import pandas as pd,numpy as np
d=pd.read_parquet('val.parquet'); d=d[(d.arm=='A')&(d.ms>=4.5)&(d.ms<6.5)]; d['cls']=np.where(d.intensity_e10>=600,'ded','par')
R=d[d.x_local.between(-75,75)]
h=pd.DataFrame({c:np.histogram(q.x_local,np.arange(-75,76,5.))[0] for c,q in R.groupby('cls')},index=np.arange(-72.5,75,5)); h['ded/par']=(h.ded/h.par).round(2); print(h.T.to_string())
w=d[d.x_local.between(0,25)]; o=d[d.x_local.between(-75,-10)|d.x_local.between(35,75)]
for n,q in (('x 0-25 ded',w[w.cls=='ded']),('x 0-25 par',w[w.cls=='par']),('rest ded',o[o.cls=='ded']),('rest par',o[o.cls=='par'])):
    print(n,len(q),'|tanx| med %.3f'%q.tanx.abs().median(),'tanx q10-90',q.tanx.quantile([.1,.5,.9]).round(3).tolist(),'y q10-50-90',q.y_local.quantile([.1,.5,.9]).round(0).tolist(),'dca med %.1f'%q.dca_source_mm.median(),'accept med %.2f'%q.p.median())
g=w[w.cls=='ded'].groupby('run').size(); b=o[o.cls=='ded'].groupby('run').size(); print('share of x 0-25 per run',(g/(g+b)).round(2).to_dict())
k=pd.crosstab([d.cls,pd.cut(d.ms,[4.5,5,5.5,6,6.5])],pd.cut(d.x_local,[-75,-50,-25,0,25,50,75])); print(k.to_string())
c=pd.read_csv('recovery_table.csv'); c=c[(c.arm=='A')&(c['view']=='x')&c.pos.between(-75,75)]; print(c.assign(b=pd.cut(c.pos,np.arange(-75,76,10)),T=np.exp(c.lnT_ded)).groupby('b',observed=True)['T'].agg(['median','min','max']).round(1).T.to_string())
