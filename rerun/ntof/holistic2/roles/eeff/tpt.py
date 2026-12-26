"""tpt.py -- tracks per own-arm trigger, by class, 1 ms.  Numerator per definition: any gated, pointing (dca<40), pointing and in the fired wall group.  -> tpt_raw.csv (even/odd)"""
from lib import *
E=E2; R=[]
runs84=[s for s in SUBS if RUN[s]>=84]
T={};n=len(E)-1; ACC={}
for s in SUBS:
    t=pq.read_table(f'cache/t/{s}.parquet',columns=['ev','ms','ded','trig_A','trig_C','trig_D','flags','wmv_A','pmv_A','wmv_C','pmv_C','wmv_D','pmv_D']).to_pandas(); k=pq.read_table(f'cache/k/{s}.parquet',columns=['ev','arm','gated','dca_source_mm','t_arr_ns','point_like']).to_pandas(); k=k[k.gated&~k.point_like]
    t['i']=np.digitize(t.ms,E)-1
    for a in 'ACD':
        g=t[t[f'trig_{a}']]; q=k[k.arm==a]; anyt=g.ev.isin(q.ev); pt=g.ev.isin(q.ev[q.dca_source_mm<40]); it=g.ev.isin(q.ev[(q.dca_source_mm<40)&(q.t_arr_ns.abs()<150)])
        for c in (0,1):
            m=g.ded==bool(c); f=lambda w:np.bincount(g.i[m],w[m].astype(float),minlength=n)[:n]
            R.append(pd.DataFrame(dict(si=SI[s],run=RUN[s],arm=a,ded=c,j=np.arange(n),n=f(pd.Series(1,index=g.index)),any=f(anyt),pt=f(pt),it=f(it))))
R=pd.concat(R); R.to_csv('tpt_raw.csv',index=False)
g=R[R.run>=84].groupby(['arm','j','ded'])[['n','any','pt','it']].sum().unstack('ded')
for a in 'ACD':
    d=g.loc[a]; o=pd.DataFrame(dict(lo=E[:-1],n_par=d[('n',0)],n_ded=d[('n',1)]))
    for c in ('any','pt','it'):
        fp,fd=d[(c,0)]/d[('n',0)],d[(c,1)]/d[('n',1)]; o[c+'_par']=fp; o[c+'_ded']=fd; o[c+'_r']=fd/fp; o[c+'_e']=fd/fp*np.sqrt((1-fp)/d[(c,0)]+(1-fd)/d[(c,1)])
    print(a); print(o.round(3).to_string())
