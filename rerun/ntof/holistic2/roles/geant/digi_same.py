"""digi.py A|C NPROC [first_batch last_batch] -- digitise + reconstruct the selected 12B events on clean overlay triggers, batches of 400 -> out/{arm}_{batch:03d}.parquet.  Existing batches are skipped, so it can be restarted.
Seeds depend only on (arm, event key), the overlay trigger is drawn at random from all clean ones with that seed."""
from dgc3 import *; N_='/media/ucla/work/ntof_pass2/holistic2/geant/dig2/'; import pickle,time; from concurrent.futures import ProcessPoolExecutor
arm,J=sys.argv[1],int(sys.argv[2]); B=240
def main():
    s=pd.read_parquet(N_+f'sel_{arm}.parquet'); x=pd.read_parquet(N_+f'steps_{arm}.parquet'); k=x.key.to_numpy(); Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); ev,st=Z['events'],Z['state']; pin,res,v=pins(arm); xy=1/(1+YX[arm]); nb=int(np.ceil(len(s)/B)); lo,hi=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,nb); print(arm,len(s),'events',nb,'batches; clean overlay triggers',len(ev),'v',v,'adc/e',ADC[arm],flush=True)
    def job(q):
        rng=np.random.default_rng([{'A':1,'C':2}[arm],251225,int(q.key)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(k,[q.key,q.key+1])
        if i==j: return None
        return dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm],xy_split=xy,v_true=v,seed=int(rng.integers(1<<31)),truth=dict(kind=q.kind,key=int(q.key),ov=int(o['eid'])))
    install(arm)
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex:
        for b in range(lo,min(hi,nb)):
            f=N_+f'out/{arm}_{b:03d}.parquet'
            if os.path.exists(f): continue
            t=time.time(); q=s.iloc[b*B:(b+1)*B]; js=[y for y in map(job,q.itertuples()) if y]; r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=4))
            for c in ('cand','error'):
                if c not in r: r[c]=None
            r['ftst']=[y['ov']['ftst_x'] for y in js]; r=r[['kind','key','ov','ftst','cand','error']]; r.to_parquet(f+'.tmp',index=False); os.replace(f+'.tmp',f); print(b,len(q),len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__': main()
