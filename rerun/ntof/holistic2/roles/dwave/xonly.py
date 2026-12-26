"""xonly.py -- can D be used with the x view alone before 20 ms?  Triggers with D wall and plastic; x candidate on the capsule band
(p0 = a + b tan, fitted on late even acquisitions, |residual| < 3 robust sigma), pass 2 against live_cm.  Background: the same with triggers of A (coinc_A, no D wall)."""
import numpy as np,pandas as pd,glob,os
from ev import p2dir
G=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trg.parquet',columns=['tag','eventId','ms','is_flash','coinc_D','coinc_A','wall_D']); G=G[G.is_flash!=1]; C=[]
for f in sorted(glob.glob('live/run_*/*/D/*.candidates.parquet')):
    run,sub=f.split('/')[1:3]; tag=os.path.basename(f).split('_D.')[0][-16:]
    for m,q in (('live',f),('pass2',str(p2dir(run,sub)/os.path.basename(f)))):
        c=pd.read_parquet(q); c=c[(c.plane=='x')&(c.dof>0)]; C.append(c.assign(mode=m,tag=tag)[['mode','tag','event_id','rank','p0','tan_theta','chi2','dof','q_sum','n_strips'] if 'n_strips' in c else ['mode','tag','event_id','rank','p0','tan_theta','chi2','dof','q_sum']])
C=pd.concat(C).merge(G.rename(columns=dict(eventId='event_id')),on=['tag','event_id']); G=G[G.tag.isin(C.tag.unique())]; C['odd']=C.tag.str[-3:].astype(int)%2==1; G['odd']=G.tag.str[-3:].astype(int)%2==1
L=C[(C['mode']=='pass2')&(C.ms>30)&C.coinc_D&~C.odd&(C['rank']==0)&(C.tan_theta.abs()<.5)]; k=np.ones(len(L),bool)
for _ in range(15): b,a=np.polyfit(L.tan_theta[k],L.p0[k],1); r=L.p0-a-b*L.tan_theta; s=1.4826*np.median(abs(r[k]-np.median(r[k]))); k=(abs(r)<2.5*max(s,5)).to_numpy()
print(f'band p0 = {a:.1f} + {b:.1f} tan mm, sigma {s:.1f} mm'); C['on']=((C.p0-a-b*C.tan_theta).abs()<3*s)&(C.tan_theta.abs()<.6); C.to_parquet('xonly_cand.parquet'); out=[]
E=[3,5,8,10,12,14,16,18,20,22,24,26,30,40,76]
for m in ('pass2','live'):
    for lo,hi in zip(E[:-1],E[1:]):
        g=G[G.odd&G.ms.between(lo,hi)]; r=dict(mode=m,lo=lo,hi=hi)
        for n,sel in (('D',g.coinc_D),('bg',g.coinc_A&~g.wall_D)):
            ids=set(zip(g[sel].tag,g[sel].eventId)); c=C[(C['mode']==m)&C.on&C.odd&C.ms.between(lo,hi)]; h=len(set(zip(c.tag,c.event_id))&ids); r['n'+n]=len(ids); r['f'+n]=h/max(len(ids),1); r['e'+n]=np.sqrt(max(r['f'+n]*(1-r['f'+n]),1e-3)/max(len(ids),1))
        r['net']=r['fD']-r['fbg']; r['enet']=np.hypot(r['eD'],r['ebg']); out.append(r)
R=pd.DataFrame(out); R.to_csv('xonly.csv',index=False); print(R.round(3).to_string())
