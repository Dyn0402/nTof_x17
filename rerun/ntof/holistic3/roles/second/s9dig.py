"""s9dig.py A|C NPROC NPERTAG -- lone 12B electrons on the noise-candidate triggers of ovsil.py (B/D alone), five tags -> s9/dig_{arm}_{k}_{batch}.parquet (restartable)"""
import os,sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/second'); from dgc4 import *; import pickle,time; from concurrent.futures import ProcessPoolExecutor
S2='/media/ucla/work/ntof_pass2/holistic3/second/s9/'; D='/media/ucla/work/ntof_pass2/holistic/digi/'; arm,J,NT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
def main():
    s=pd.read_parquet(D+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[3000:]; x=pd.read_parquet(D+f'steps_{arm}.parquet'); x=x[x.key.isin(s.key)].reset_index(drop=True); K=x.key.to_numpy(); pin,res,v=pins(arm); install(arm); t0=time.time()
    for b in range((NT+199)//200):
        for k in range(5):
            f=S2+f'dig_{arm}_{k}_{b:02d}.parquet'
            if os.path.exists(f): continue
            Z=pickle.load(open(S2+f'ov_{arm}_{k}.pkl','rb')); ev=Z['events']; js=[]
            for q in s.iloc[(b*5+k)*200:(b*5+k+1)*200].itertuples():
                rng=np.random.default_rng([{'A':1,'C':2}[arm],2712,k,int(q.key)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(K,[q.key,q.key+1])
                if i<j: js.append(dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm],xy_split=1/(1+YX[arm]),v_true=v,seed=int(rng.integers(1<<31)),truth=dict(kind=q.kind,key=int(q.key),ov=int(o['eid']))))
            with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],Z['state'],arm)) as ex: r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=5))
            for c in ('cand','error'):
                if c not in r: r[c]=None
            r['k']=k; r[['kind','key','ov','k','cand','error']].to_parquet(f); print(arm,k,b,len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t0),flush=True)
if __name__=='__main__': main()
