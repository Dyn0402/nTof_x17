"""predict.py -- fraction of 12B tracked events with a second track after the pass-2 reconstruction and all the data's cuts, against the data (>= 25 ms, captures and cosmics removed, accidentals subtracted).
Lone electrons: the rate of a second track comes from the noise triggers that are used again and again, so it is listed but replaced by the close fakes (< 40 mm) of reco's 30,000-event sample, as in team/physics (results 8)."""
import json,numpy as np,pandas as pd,sys
W='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/'; st=json.load(open(W+'strata.json')); tot=sum(st.values())
DATA={'A':(.43,.01),'C':(.385,.013)}; FAKE={'A':(.05,.02),'C':(.02,.01)}; REAL={'A':(.96,.07),'C':(.84,.06)}
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
rows=[]
for a in 'AC':
    R=pd.read_parquet(W+f'b12_{a}.parquet'); G=[[t for t in tr(c) if ok(*t)] for c in R.cand]; R['n']=[len(g) for g in G]; p={}
    R['close']=[any(max(abs(g[i][0]['p0']-g[j][0]['p0']),abs(g[i][1]['p0']-g[j][1]['p0']))<40 for i in range(len(g)) for j in range(i)) for g in G]; l=R[R.file=='lone']; print(a,'lone electrons with a second track within 40 mm:',int(l.close.sum()),'of',int((l.n>=1).sum()),'(further away: the re-used noise triggers)',int(((l.n>=2)&~l.close).sum()))
    for k in ('pair','near','lone'):
        g=R[R.file==k]; N=len(g); p1,p2=(g.n>=1).mean(),(g.n>=2).mean(); p[k]=(p1,p2,(p2*(1-p2)/N)**.5); print(a,f'{k:5s} share {100*st[k]/tot:6.3f} %  events {N}  P(>=1) {p1:.3f}  P(>=2) {p2:.4f} +- {p[k][2]:.4f}')
    den=sum(st[k]*p[k][0] for k in p)/tot; q=[100*st[k]/tot*p[k][1]/den for k in ('pair','near')]; dq=[100*st[k]/tot*p[k][2]/den for k in ('pair','near')]
    own=sum(q); e=np.hypot(*dq); r,dr=REAL[a]; f,df=FAKE[a]; P=own*r+f; dP=np.sqrt((e*r)**2+(own*dr)**2+df**2); d,dd=DATA[a]
    print(f'{a}: own second electrons {own:.3f} +- {e:.3f} %, x real/digitised {r} + fakes {f} = {P:.3f} +- {dP:.3f} %; data {d} +- {dd} -> data/prediction {d/P:.2f} +- {d/P*np.hypot(dd/d,dP/P):.2f}'); rows.append(dict(arm=a,own=own,own_err=e,prediction=P,prediction_err=dP,data=d,data_err=dd,ratio=d/P,ratio_err=d/P*np.hypot(dd/d,dP/P)))
pd.DataFrame(rows).to_csv(sys.argv[1] if len(sys.argv)>1 else W+'prediction.csv',index=False)
