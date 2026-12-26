"""cutsplit.py -- close/cut.py, unchanged, on halves of the data: run-number parity and sub-run parity.  -> cut_split.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); import cut as K
par={'run even':lambda d:d.run.astype(str).str.extract(r'(\d+)')[0].astype(int).to_numpy()%2==0,'sub-run even':lambda d:d[[c for c in('subrun','sub') if c in d][0]].str[-4:].astype(int).to_numpy()%2==0}; O0=dict(ON=K.ON,RN=K.RN,B=K.B,R=K.R); out=[]
for nm,p in par.items():
    for want in (True,False):
        for k,v in O0.items(): setattr(K,k,v[p(v)==want])
        for T in (9,.85):
            for a in 'AC': x,_=K.one(a,T); out.append(dict(split=nm if want else nm.replace('even','odd'),**x))
for k,v in O0.items(): setattr(K,k,v)
for T in (9,.85):
    for a in 'AC': x,_=K.one(a,T); out.append(dict(split='all',**x))
D=pd.DataFrame(out); D['stat_err']=np.hypot(D.data_err,20*0+D.random_err)/D.expected; D['f_cut']=D['T'].map({9:'none',.85:'f < 0.85'}); D=D[['split','arm','f_cut','N','pairs','random','cosmic','data','data_err','expected','ratio','stat_err','err']]; pd.set_option('display.width',220); print(D.sort_values(['arm','f_cut']).round(3).to_string()); D.to_csv('cut_split.csv',index=False)
for a in 'AC':
    for s in ('run','sub-run'):
        for c in ('none','f < 0.85'): e,o=(D[(D.arm==a)&(D.f_cut==c)&(D.split==f'{s} {h}')].iloc[0] for h in ('even','odd')); print(a,s,c,'even-odd %.3f +- %.3f'%(e.ratio-o.ratio,np.hypot(e.stat_err,o.stat_err)))
