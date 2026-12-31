"""data2.py -- capture tracks on/off the capsule: share at the fired wall group (dedi's selection), plastic amplitude, charge, angle, position; 4-14 ms par + 8-14 ms ded, same subtraction as data1; -> data2.csv, sample.parquet (signed weights, all rows 4-14 ms and late)"""
import os,numpy as np,pandas as pd; from data1 import *; from img1 import sample
s=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic8/dedi/trk_sel.parquet',columns=['tag','event_id','arm','q_total']).assign(sel=True); t=tracks()
X_=[]
for a in 'AC':
    x,l=sample(a); x=x.assign(late=0); l=l.assign(W=l.w,late=1); q=pd.concat([x,l]); q['tag']=q.tag.astype(str); z=s[s.arm==a].copy(); z['tag']=z.tag.astype(str); z=z.sort_values('q_total').drop_duplicates(['tag','event_id'],keep='last'); q=q.merge(z[['tag','event_id','q_total','sel']].rename(columns=dict(q_total='qs')),on=['tag','event_id'],how='left'); q['sel']=q.sel.fillna(False).astype(bool)&(q.qs==q.q_total); X_.append(q.drop(columns=['qs']))
q=pd.concat(X_); q['off']=q.px.abs()>40; q.to_parquet(ME+'sample.parquet',index=False)
g=lambda m:q[m].groupby(['late','off','arm'])
T=pd.DataFrame(dict(W=g(q.W!=0).W.sum(),matched=g(q.sel).W.sum()/g(q.W!=0).W.sum()))
for nm,c in(('plastic mV',q.plastic_mv_this_arm),('wall mV',q.wall_mv_this_arm),('q/path',q.q_rel)):
    def med(k):
        o=np.argsort(c.loc[k.index].to_numpy() if False else k[nm].to_numpy()); w=k.W.to_numpy()[o]; cu=np.cumsum(w)/w.sum(); return k[nm].to_numpy()[o][np.searchsorted(cu,.5)]
    q[nm]=c; T[nm+' median']=q[q.sel].groupby(['late','off','arm'])[[nm,'W']].apply(med)
T.to_csv(ME+'data2.csv'); print(T.round(3).to_string())
for a in 'AC':
    for nm,b in(('plastic_mv_this_arm',np.r_[100,150,200,250,300,400,500,700,1000,2000]),('tanx',np.arange(-.5,.51,.1)),('tany',np.arange(-.5,.51,.1)),('x_local',np.arange(-200,201,50)),('y_local',np.arange(-200,201,50))):
        for lab,m in(('cap on',(q.late==0)&~q.off),('cap off',(q.late==0)&q.off),('late off',(q.late==1)&q.off)): k=q[m&(q.arm==a)&q.sel]; h=np.histogram(k[nm],b,weights=k.W)[0]; print(a,nm,lab,(h/h.sum()).round(3))
