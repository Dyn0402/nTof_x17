"""Probability of a gated track in A (or C) for triggers of ANOTHER arm only (unrelated + scattered) and of the own arm only, against time; production runs."""
import pandas as pd,numpy as np,glob,os
fs=[f for f in sorted(glob.glob('../match/slimev/run_1*events.parquet'))][::6]; b=[2,3,4,5,6,8,10,13,17,25,40,76]; N=[];
TT=pd.read_parquet('trk.parquet',columns=['run','subrun','event_id','arm','low_charge','b_box'],filters=[('arm','in',['A','C'])]); TT=TT[(TT.low_charge!=1)&(TT.b_box!=1)]
for f in fs:
    p=os.path.basename(f).split('_'); run='_'.join(p[:2]); sub='_'.join(p[2:-2]); s=f'/media/dylan/data/x17/sept26_prelim/stage1/candidates_{run}_{sub}.parquet'
    if not os.path.exists(s): continue
    e=pd.read_parquet(f,columns=['eventId','t_dream_ns','is_flash']); e=e[(e.is_flash==0)]; c=pd.read_parquet(s,columns=['eventId','coinc_A','coinc_B','coinc_C','coinc_D']); 
    for x in 'ABCD': c[x]=c['coinc_'+x].fillna(False).astype(bool)
    m=e.merge(c[['eventId',*'ABCD']],on='eventId'); t=TT[(TT.run==run)&(TT.subrun==sub)]
    for a in 'AC': m['t'+a]=m.eventId.isin(t[t.arm==a].event_id)
    m['b']=pd.cut(m.t_dream_ns/1e6,b).astype(str); m['k']=m[list('ABCD')].sum(1); 
    for a,o in (('A','BCD'),('C','ABD')):
        N.append(m[m.k==1].assign(own=m[a]).groupby(['b','own'])['t'+a].agg(['sum','size']).reset_index().assign(arm=a)); N.append(m[(m.k==1)&m[{'A':'C','C':'A'}[a]]].groupby('b')['t'+a].agg(['sum','size']).reset_index().assign(arm=a,own='opposite'))
n=pd.concat(N); n['own']=n.own.astype(str); g=n.groupby(['arm','own','b'])[['sum','size']].sum(); g['p']=g['sum']/g['size']; r=g.p.unstack('own').reset_index(); r=r[r.b!='nan'].copy(); r['o']=r.b.str.extract(r'\((\d+)').astype(int); r=r.sort_values(['arm','o']); r['unrel_share']=r['False']/r['True']; print(r.round(4).to_string()); r.to_csv('unrel.csv',index=False); print(len(fs),'files')
