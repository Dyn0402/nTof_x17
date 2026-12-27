"""judge_ac.py -- pass 2 against the test reconstructions on the same triggers (ev_ac.parquet).  Criteria fixed before the output was seen:
 gain = more own-wall tracks pointing to the capsule (dca < 40 mm) AND fewer gated tracks without own wall, in the odd acquisitions, per time slice and pulse type.
 err of the change: matched events: tracks gained and lost are counted event by event, err = sqrt(gained + lost)."""
import pandas as pd,numpy as np
T=pd.read_parquet('ev_ac.parquet'); T=T[T.g]; T['cls']=np.where(T.I>=600,'ded','par'); T['pt']=T.wall&(T.dca<40); B=[1,2,3,4,5,6,8,10,12,14]; T['bin']=pd.cut(T.ms,B,right=False,labels=B[:-1]).astype(float)
key=T.groupby(['arm','tag'])['mode'].unique(); R=[]
tags=sorted(T.tag.unique()); half={t:i%2 for i,t in enumerate(tags)}; T['half']=T.tag.map(half)
for m in [x for x in T['mode'].unique() if x!='pass2']:
    ok={k for k,v in key.items() if m in v and 'pass2' in v}; S=T[[k in ok for k in zip(T.arm,T.tag)]]
    for (a,c,b),q in S.groupby(['arm','cls','bin']):
        for h in ('all','odd'):
            z=q if h=='all' else q[q.half==1]; n,p=z[z['mode']==m],z[z['mode']=='pass2']; ev=lambda d:set(zip(d.tag,d.event_id)); e1,e0=ev(n[n.pt]),ev(p[p.pt]); g,l=len(e1-e0),len(e0-e1)
            R.append(dict(mode=m,half=h,arm=a,cls=c,lo=b,pt_new=len(e1),pt_p2=len(e0),change=len(e1)/max(len(e0),1)-1,err=np.sqrt(g+l)/max(len(e0),1),gained=g,lost=l,nowall_new=int((~n.wall).sum()),nowall_p2=int((~p.wall).sum()),nowall_ratio=(~n.wall).sum()/max((~p.wall).sum(),1)))
R=pd.DataFrame(R); R.to_csv('judge_refit.csv',index=False); print(len(tags),'acquisitions'); print(R[R.half=='all'].drop(columns='half').round(2).to_string()); print('ODD'); print(R[(R.half=='odd')&(R['mode']=='refit')].drop(columns='half').round(2).to_string())
# the prediction: chamber A, x = 0-25 mm, 5-6 ms, dedicated
for m in T['mode'].unique():
    q=T[(T['mode']==m)&(T.arm=='A')&T.pt]; f=lambda c:((q.cls==c)&(q.ms>=5)&(q.ms<6)); x=q.x_local.between(0,25); y=q.x_local.between(-75,75)&~x; print(m,'A 5-6 ms dedicated: x 0-25:',(f('ded')&x).sum(),' rest of -75..75:',(f('ded')&y).sum(),'| parasitic:',(f('par')&x).sum(),(f('par')&y).sum())
# false perpendicular tracks (pileup2.py): own-wall gated tracks, all pointings, 4-8 ms
q=T[T.wall&T.ms.between(4,8)]; q=q.assign(k=np.where(q.tanx.abs()<.04,'|tanx|<.04',np.where(q.tanx.abs()>.08,'|tanx|>.08','between'))); print(q.groupby(['arm','cls','k','mode']).size().unstack('mode').to_string())
S=R[(R.half=='all')&(R['mode']=='refit')]
for a in 'AC':
    for lo,hi in ((1,4),(4,8),(8,14)):
        for c in ('ded','par'):
            z=S[(S.arm==a)&(S.cls==c)&(S.lo>=lo)&(S.lo<hi)]; n=z.pt_p2.sum()
            if n: print(f'{a} {c} {lo}-{hi} ms: pointing wall tracks {n} -> {z.pt_new.sum()} (gained {z.gained.sum()}, lost {z.lost.sum()}) = {(z.pt_new.sum()/n-1)*100:+.0f} +- {np.sqrt(z.gained.sum()+z.lost.sum())/n*100:.0f} %; no wall {z.nowall_p2.sum()} -> {z.nowall_new.sum()}')
