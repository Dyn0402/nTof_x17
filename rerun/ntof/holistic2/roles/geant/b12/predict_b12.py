"""predict_b12.py <dir> [out.csv] -- fraction of tracked 12B events with a second track after the pass-2 reconstruction and the data's cuts, per chamber (own arm) and for three beam places in the capsule, against the data.
From rerun/ntof/pass2/pair_deficit/b12_sample/predict.py; new: X-ray stratum, no cut on the shape of the points, event weights (truth.parquet).  own = sum over strata of (weighted truth) x (weighted share found >= 2) / the same for >= 1.
The noise of re-used overlay triggers makes second tracks beside lone electrons too: this rate b (lone, >= 2) is subtracted from the found share of the strata xray and near.  Lone electrons themselves count only through FAKE."""
import json,sys,numpy as np,pandas as pd
W=sys.argv[1].rstrip('/')+'/'; T=pd.read_parquet(W+'truth.parquet'); PL=[c for c in T if c.startswith('w_')]; KS=('pair','xray','near','lone')
DATA={'A':(.43,.01),'C':(.385,.013)}; FAKE={'A':(.05,.02),'C':(.02,.01)}; REAL={'A':(.96,.07),'C':(.84,.06)}   # 24 December; the lead replaces them
def tr(js):
    by={}
    for c in json.loads(js) if isinstance(js,str) else []:
        if c.get('track_id',-1)>=0: by.setdefault(c['track_id'],{})[c['plane']]=c
    return [(d['x'],d['y']) for d in by.values() if len(d)==2]
def ok(x,y): return all([x['track_gated'] and y['track_gated'],abs(x['tan_theta'])<.5 and abs(y['tan_theta'])<.5,x['t0']<=300 and y['t0']<=300,not(x['n_flagged_strips']>=x['n_strips'] or y['n_flagged_strips']>=.5*y['n_strips']),min(x['n_sig5'],y['n_sig5'])>=1])
rows=[]
for a,g in(('A',2),('C',3)):
    R=pd.read_parquet(W+f'b12_{a}.parquet')[['eventID','file','cand']]; R['n']=[sum(ok(*t) for t in tr(c)) for c in R.cand]; t=T[T.arm==g]; R=R.merge(t[['eventID','kind']+PL],on='eventID',how='left',validate='one_to_one'); assert (R.kind==R.file).all()
    for w in PL:
        num=den=v=0.; o=dict(chamber=a,place=w[2:]); L=R[R.kind=='lone']; b=(L[w]*(L.n>=2)).sum()/max(L[w].sum(),1e-9)
        for k in KS:
            q=R[R.kind==k]; s=t[t.kind==k][w].sum(); o['true_'+k+'_%']=100*s/t[w].sum()
            if len(q)==0: continue
            f=s/q[w].sum(); den+=f*(q[w]*(q.n>=1)).sum()
            if k!='lone': z=(q[w]*(q.n>=2)).sum()-(b*q[w].sum() if k!='pair' else 0.); num+=f*z; v+=f*f*(q[w]**2*(q.n>=2)).sum(); o['found_'+k]=int((q.n>=2).sum())
        own=100*num/den; e=100*v**.5/den; r,dr=REAL[a]; f,df=FAKE[a]; P=own*r+f; dP=np.sqrt((e*r)**2+(own*dr)**2+df**2); d,dd=DATA[a]; o.update(own=own,own_err=e,own_err_rel=e/max(own,1e-9),prediction=P,prediction_err=dP,data=d,data_err=dd,ratio=d/P,ratio_err=d/P*np.hypot(dd/d,dP/P)); rows.append(o)
R=pd.DataFrame(rows); print(R.round(3).T.to_string(header=False)); R.to_csv(sys.argv[2] if len(sys.argv)>2 else W+'prediction.csv',index=False)
