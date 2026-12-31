"""sens.py -- robustness of the data value (off-capsule capture tracks, A + C, 3-16 ms): acceptance of the sideband, matched wall group, even / odd runs, dedicated against parasitic"""
import numpy as np,pandas as pd; from data1 import *
d=tracks(); d=d[d.trig_this_arm]; s=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic8/dedi/trk_sel.parquet',columns=['tag','event_id','arm','q_total']).sort_values('q_total').drop_duplicates(['tag','event_id','arm'],keep='last'); s['tag']=s.tag.astype(str); d['tag']=d.tag.astype(str); s['arm']=s.arm.astype(str); d['arm']=d.arm.astype(str); d=d.merge(s.rename(columns=dict(q_total='qs')),on=['tag','event_id','arm'],how='left'); d['sel']=d.qs==d.q_total; dt=np.diff(E)
def val(a,c,cut,R=1.5,P=None,lo=3,hi=16):
    q=d[(d.arm==a)&(d.ded==(c=='ded'))&cut]; P=P or prot(a,c); it=q.t_arr_ns.between(T1,T2); sb=q.t_arr_ns.between(S1,S2); m=q.px.abs()>40; H=lambda k,p=1:np.histogram(q.ms[m&k],E,weights=q.w[m&k]**p)[0]; y=(H(it)-R*H(sb))/P/dt; v=(H(it,2)+R*R*H(sb,2))/P**2/dt**2; l,e,_=fitlate(y,v,E); k=(E[:-1]>=lo)&(E[1:]<=hi); return ((y-l)*dt)[k].sum(),np.sqrt((v*dt**2)[k].sum())
al=np.ones(len(d),bool); X_=pd.read_csv('den.csv')
for lo,hi in((3,16),(8,16)):
    print(lo,hi,'ms')
    for a in 'AC':
        for c in('par','ded'):
            if lo<8 and c=='ded': continue
            r=dict(base=val(a,c,al,lo=lo,hi=hi),side08=val(a,c,al,1.2,lo=lo,hi=hi),side12=val(a,c,al,1.8,lo=lo,hi=hi),no_side=val(a,c,al,0.,lo=lo,hi=hi),wallmatch=val(a,c,d.sel.to_numpy(),0.3,lo=lo,hi=hi))
            for o in(0,1): r['odd' if o else 'even']=val(a,c,(d.nrun%2==o).to_numpy(),P=X_[(X_.arm==a)&(X_.cls==c)&(X_.odd==o)].protons.iloc[0]/7e12,lo=lo,hi=hi)
            print(a,c,{k:'%.3f+-%.3f'%v for k,v in r.items()})
