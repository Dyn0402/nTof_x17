"""capdigi.py A|C NPROC NBATCH|0 cap|b12 -- (b12: 12B events of the classes near and lone that geant had selected but not digitised, out12/) capture events through dgc3.py (the digitiser and reconstruction of geant's and second's 12B events), clean overlay triggers of run_145 -> dig/out/{arm}_{batch}.parquet"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/geant'); from dgc3 import *; import pickle,time; from concurrent.futures import ProcessPoolExecutor
N_='/media/ucla/work/ntof_pass2/holistic4/captrk/dig/'; arm,J=sys.argv[1],int(sys.argv[2]); B=240; SM=sys.argv[4] if len(sys.argv)>4 else 'cap'; NBM=int(sys.argv[3]) if len(sys.argv)>3 else 0; OD=dict(cap='out',b12='out12',clos='outcl')[SM]; os.makedirs(N_+OD,exist_ok=True)
def main():
    
    if SM=='clos': G='/media/ucla/work/ntof_pass2/holistic2/geant/dig/'; s=pd.read_parquet(G+f'sel_{arm}.parquet'); s=s[(s.kind=='pair')&(s.s>24)].sample(240,random_state=11); s['key0']=s.key; x=pd.read_parquet(G+f'steps_{arm}.parquet',filters=[('key','in',list(s.key))])
    elif SM=='cap': s=pd.read_parquet(N_+f'sel_{arm}.parquet'); x=pd.read_parquet(N_+f'steps_{arm}.parquet')
    else:
        G='/media/ucla/work/ntof_pass2/holistic2/geant/dig/'; import glob; s=pd.read_parquet(G+f'sel_{arm}.parquet'); s=s[~s.key.isin(pd.concat([pd.read_parquet(f,columns=['key']) for f in glob.glob(G+f'out/{arm}_*.parquet')]).key)]; s=pd.concat([s[s.kind=='near'].sample(480,random_state=5),s[s.kind=='lone'].sample(240,random_state=5)]).sample(frac=1,random_state=6); s['key0']=s.key; x=pd.read_parquet(G+f'steps_{arm}.parquet',filters=[('key','in',list(s.key))])
    k=x.key.to_numpy(); assert (np.diff(k)>=0).all(); Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); ev,st=Z['events'],Z['state']; pin,res,v=pins(arm); xy=1/(1+YX[arm]); nb=int(np.ceil(len(s)/B)); print(arm,len(s),nb,'batches',flush=True); install(arm)
    def job(q):
        rng=np.random.default_rng([{'A':1,'C':2}[arm],291226,int(q.key)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(k,[q.key0,q.key0+1])
        if i==j: return None
        return dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm],xy_split=xy,v_true=v,seed=int(rng.integers(1<<31)),truth=dict(kind=q.kind,key=int(q.key),ov=int(o['eid'])))
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex:
        for b in range(min(nb,NBM) if NBM else nb):
            f=N_+OD+f'/{arm}_{b:03d}.parquet'
            if os.path.exists(f): continue
            t=time.time(); q=s.iloc[b*B:(b+1)*B]; js=[y for y in map(job,q.itertuples()) if y]; r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=4))
            for c in ('cand','error'):
                if c not in r: r[c]=None
            r[['kind','key','ov','cand','error']].to_parquet(f+'.tmp',index=False); os.replace(f+'.tmp',f); print(arm,b,len(q),len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__': main()
