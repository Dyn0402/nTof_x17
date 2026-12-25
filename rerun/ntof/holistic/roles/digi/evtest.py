"""evtest.py A|C NPROC N -- T-a: the SAME digitised single electrons (lone_p of sel_*) added to the raw waveforms of (L) lost triggers: late, own arm, no good track; (F) found triggers: late, own arm, one good track; (Q) quiet triggers of other arms.
Found = good track with both views within 8 mm of the true electron. Also noise per event (rms after common mode, and rms of the common mode) of L, F, Q. -> evtest_{arm}.parquet, evnoise_{arm}.parquet"""
from dgc import *; import pickle; from concurrent.futures import ProcessPoolExecutor
arm,J,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); f=pd.read_parquet(P+f'/holistic/match/flags3/{RUN}_{SUB}.parquet',columns=['eventId','t_ns','arm']).rename(columns={'arm':'a'}); f['ms']=f.t_ns/1e6; ac={'A':0,'C':2}[arm]
def job(z):
    b,k,j,s=z; r=DG.run_one(j); g=good(r.get('cand')); hit=False
    for X,Y in g:
        rx=abs(199.4-X['p0']+X['tan_theta']*(s[:,2]-35.1)-s[:,0]); ry=abs(Y['p0']-199.4-Y['tan_theta']*(s[:,2]-35.1)-s[:,1]); hit|=bool(np.quantile(rx,.3)<8 and np.quantile(ry,.3)<8)
    return dict(base=b,key=k,ov=j['eid'],hit=hit,n=len(g))
def main():
    ov=DG.Overlay(arm,RUN,SUB,TAG,max_hits=10**9,n_max=10**6); st=ov.state(); E={e['eid']:e for e in ov.events}; t=pd.read_parquet(P+f'/stage3_vt/tracks_{RUN}_{SUB}.parquet',columns=['arm','tag','event_id','gated']); t=t[(t.arm==arm)&(t.tag==TAG)&t.gated.fillna(False).astype(bool)].event_id.value_counts()
    q=f[f.eventId.isin(E)&f.ms.between(25,76)]; own=q[q.a==ac].eventId.astype(int); L=[e for e in own if e not in t.index]; F=[e for e in own if t.get(e,0)==1]; Q=[e['eid'] for e in pickle.load(open(O+f'overlay_{arm}.pkl','rb'))['events']]; Q=[e for e in Q if e in set(q[q.a!=ac].eventId)]; print(arm,'own-arm late',len(own),'lost',len(L),'found',len(F),'quiet',len(Q),flush=True)
    R=[]
    for b,ids in (('L',L),('F',F),('Q',Q)):
        for e in ids:
            o=E[e]; d=dict(base=b,eid=e)
            for p in 'xy':
                w=o[p]-ov.ped[p][None,:]; cm=np.median(w.reshape(len(w),8,64),axis=2); r=w-np.repeat(cm,64,axis=1); s=1.4826*np.median(abs(r-np.median(r,0)),0); d['rms_'+p]=float(np.median(s)); d['cm_'+p]=float(np.std(cm)); d['nhit_'+p]=int((r.max(0)>5*ov.hf_noise[p]).sum())
            R.append(d)
    pd.DataFrame(R).to_parquet(O+f'evnoise_{arm}.parquet')
    s=pd.read_parquet(O+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[:N]; x=pd.read_parquet(O+f'steps_{arm}.parquet'); k=x.key.to_numpy(); pin,res,v=pins(arm); jobs=[]
    for q_ in s.itertuples():
        i,j=np.searchsorted(k,[q_.key,q_.key+1]); d=x.iloc[i:j]; m=d[d.trackID==d.groupby('trackID').edep.sum().idxmax()][['u','v','w']].to_numpy()
        for b,ids in (('L',L),('F',F),('Q',Q)):
            rng=np.random.default_rng([ac,int(q_.key),ord(b)]); o=E[ids[rng.integers(len(ids))]]; r2=np.random.default_rng([ac,int(q_.key)]); jobs.append((b,int(q_.key),dict(eid=int(o['eid']),steps=d[['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(r2.choice(res)),adc_per_e=ADC[arm],xy_split=1/(1+YX[arm]),v_true=v,seed=int(r2.integers(1<<31)),truth={}),m))
    install(arm)
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: X=pd.DataFrame(ex.map(job,jobs,chunksize=6))
    X.to_parquet(O+f'evtest_{arm}.parquet'); print(arm,X.groupby('base').hit.agg(['mean','size']).round(3).to_string(),flush=True)
main()
