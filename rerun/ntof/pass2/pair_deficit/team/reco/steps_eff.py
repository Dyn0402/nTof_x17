"""steps_eff.py -- the data's cuts applied one after the other to the re-digitised events: eps1 and eps2 per step, matched to truth."""
import json,numpy as np,pandas as pd,sys
O='/media/ucla/work/ntof_pass2/pair5/team/reco/out/'; G='/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/'; H=199.29
TC={'A':151.,'C':296.}
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
STEPS=['gated_reco','|tan|<0.5','t0<=300','not censored','low_charge r28']
def ok(x,y,k):
    c=[x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,
       not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']), min(x['n_sig5'],y['n_sig5'])>=1]
    return all(c[:k+1])
for a in 'AC':
    for w in ('pairs','singles'):
        try: R=pd.read_parquet(O+f'{w}_{a}.parquet'); L=pd.read_parquet(O+f'{w}_{a}_lep.parquet')
        except FileNotFoundError: continue
        nleg=L[(L.tan_u.abs()<.5)&(L.tan_v.abs()<.5)].groupby(['file','eventID'])
        Lk={k:g for k,g in nleg}; rows=[]
        for r in R.itertuples():
            g=Lk.get((r.file,r.eventID)); T=tr(r.cand); o=dict(trig=r.trig,nl=0 if g is None else len(g),file=r.file,eventID=r.eventID)
            if g is not None and len(g)>=2: o['d']=max(abs(g.u_mesh.iloc[0]-g.u_mesh.iloc[1]),abs(g.v_mesh.iloc[0]-g.v_mesh.iloc[1]))
            for k in range(5):
                q=[t for t in T if ok(*t,k)]; o[f'n{k}']=len(q)
                m=0
                if g is not None:
                    free=list(range(len(q)))
                    for l in g.itertuples():
                        c=sorted((max(abs(q[i][0]['p0']-(H-l.u_mesh)),abs(q[i][1]['p0']-(H+l.v_mesh))),i) for i in free)
                        if c and c[0][0]<10: m+=1; free.remove(c[0][1])
                o[f'm{k}']=m
            rows.append(o)
        Q=pd.DataFrame(rows); Q.to_parquet(O+f'steps_{w}_{a}.parquet')
        s=lambda v:f'{v.mean():.3f}+-{np.sqrt(v.mean()*(1-v.mean())/len(v)):.3f}'
        print(f'== {a} {w}: events {len(Q)}, triggered {int(Q.trig.sum())}, leptons in line-acceptance',Q[Q.trig].nl.value_counts().to_dict())
        q=Q[Q.trig]
        for k in range(5):
            if w=='pairs': print(f'  {STEPS[k]:16s} P(>=1) {s(q[f"n{k}"]>=1)}  P(>=2) {s(q[f"n{k}"]>=2)}  both matched {s(q[f"m{k}"]>=2)} | untriggered P(>=2) {s(Q[~Q.trig][f"n{k}"]>=2)} | line-acc both {s(q[q.nl>=2][f"n{k}"]>=2)}')
            else: print(f'  {STEPS[k]:16s} P(>=1) {s(q[f"n{k}"]>=1)}  P(>=2) {s(q[f"n{k}"]>=2)}  matched {s(q[f"m{k}"]>=1)}')
        if w=='pairs':
            for lo,hi in ((0,12),(12,24),(24,40),(40,80),(80,400)):
                z=q[(q.d>=lo)&(q.d<hi)]; print(f'   sep {lo}-{hi}: n {len(z)} P(>=2) {s(z.n4>=2)} matched {s(z.m4>=2)}')
