"""last2.py -- composition of the still unmatched triggers, low bunches, null-time rows by reason, exact bookkeeping -> bookkeeping.csv, unmatched.csv"""
from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220); WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130)
b=pd.read_csv('book2.csv'); s=b.select_dtypes('number').sum(); K=['flash','matched','unmatched','zero_hit','burst_no_ntof','burst_no_ntof_zero','small_burst']; print('recorded',int(s.n_rec),'sum of reasons',int(s[K].sum()),'difference',int(s.n_rec-s[K].sum()))
b['diff']=b.n_rec-b[K].sum(axis=1); print(b[b['diff']!=0][['run','subrun','n_rec','diff']].head(12))
b1=pd.read_csv('book1.csv'); m=b1.merge(b,on=['run','subrun'],suffixes=('_1','')); m[['run','subrun','n_rec']+K+['diff','n_stage1','n_slim','n_match','s2_A','s2_B','s2_C','s2_D','s3_rows','s3_gated','s3_null','s3_gated_null','id_missing']].to_csv('bookkeeping.csv',index=False)
u=pd.read_parquet('unm2.parquet'); o=np.zeros(len(u),int); w1=np.zeros(len(u),bool); p1=w1.copy(); both=w1.copy(); loose=w1.copy()
for a in'ABCD':
    w=(u['wmv_'+a]>.85*WE[a]).values; p=(u['pmv_'+a]>.85*PE[a]).values; dt=(u['tp_'+a]-u['tw_'+a]).abs().values; w1|=w; p1|=p; both|=w&p; loose|=(u['wmv_'+a]>.6*WE[a]).values&(u['pmv_'+a]>.6*PE[a]).values&(dt<8)
u['kind']=np.select([both,loose,w1&p1,p1,w1],['both legs, |dt|>6 ns','both legs, one at 0.60-0.85 of the edge','legs in different arms','plastic only','wall only'],'nothing'); u['slice']=pd.cut(u.t_ns/1e6,[0,3,8,20,80]); t=pd.crosstab(u.kind,u.slice,margins=True); print(t); t.to_csv('unmatched.csv'); print('old flag matched among them',u.matched.mean())
B=pd.read_parquet('match3_bunch.parquet'); print(B.columns.tolist()); f=B[(B.n>=40)]; c=[x for x in B.columns if x.startswith('m')]; print(c); k=[x for x in ('m2','matched2','f2') if x in B.columns]; 
if k: 
    v=f[k[0]]; v=v/f.n if v.max()>1.5 else v; g=f.assign(v=v); print('bunches n>=40 below .9:',(v<.9).sum(),'below .8',(v<.8).sum(),'of',len(g)); print(g.sort_values('v').head(12)[['run','subrun','bunch','n','E','v']])
    g['pos']=g.groupby(['run','subrun'],observed=True).cumcount()/g.groupby(['run','subrun'],observed=True).n.transform('size'); print('by position in the sub-run',g.groupby(pd.cut(g.pos,5)).apply(lambda q:np.average(q.v,weights=q.n)).round(4).to_dict())
