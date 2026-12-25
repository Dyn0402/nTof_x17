"""sel.py -- the frozen selection of pairs/c2.py applied to the data: A-C, A-D, C-D events, beam and beam-off, joined to match/flags3 (scintillators of every arm). -> sel_beam.parquet, sel_cosmic.parquet"""
import os; os.chdir('/media/ucla/work/ntof_pass2/holistic/pairs'); import sys; sys.argv=['c2.py','both']; sys.path.insert(0,'.'); import pandas as pd,numpy as np; from cross_tab import CAP
H='/media/ucla/work/ntof_pass2/holistic/'
def base(d): return (d.dt.abs()<150)
def sig(d): return base(d)&(d.doca<20)&(d.vax<20)&((d.vy-CAP[1]).abs()<45)
def sb(d): return base(d)&(d.doca<20)&d.vax.between(30,60)&((d.vy-CAP[1]).abs()<45)
FL=['eventId','matched','arm','bunch']+[f'{c}_{a}' for a in 'ACD' for c in('wmv','tw','wg','wboth','pmv','tp','pb')]
if __name__=='__main__':
    for nm in ('beam','cosmic'):
        J=pd.read_parquet(f'cache/cross_{nm}.parquet'); J=J[base(J)&(J.doca<20)&((J.vy-CAP[1]).abs()<45)&(J.vax<60)].copy(); J['sig']=sig(J); J['sb']=sb(J); J['run']=J.run.astype(str); J['subrun1']=J.subrun1.astype(str); O=[]
        for (r,s),q in J.groupby(['run','subrun1']):
            f=f'{H}match/flags3/{r}_{s}.parquet'
            if os.path.exists(f):
                g=pd.read_parquet(f,columns=FL).rename(columns={'arm':'darm','bunch':'fbunch'}).drop_duplicates('eventId'); q=q.merge(g,left_on='event_id1',right_on='eventId',how='left')
            O.append(q)
        J=pd.concat(O,ignore_index=True); J.to_parquet(f'../acscat/sel_{nm}.parquet'); print(nm,len(J),'joined',J.eventId.notna().mean() if 'eventId' in J else 0)
        for p in ('AC','AD','CD'):
            for lo,hi in ((8,12),(12,25),(25,76)):
                j=J[(J.pair==p)&(J.ms>=lo)&(J.ms<hi)] if nm=='beam' else J[J.pair==p]; print(p,lo,hi,'sig',j.sig.sum(),'109-150',(j.sig&j.open.between(109,150)).sum(),'sb',j.sb.sum())
