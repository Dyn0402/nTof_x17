"""camp_job2.py LIST OUT CODE -- lean version of camp_job.py: one child process per acquisition, only its own rows of the trigger table, a result file per acquisition.
Original: camp_job.py LIST OUT -- on a worker: states and recovery times of the listed acquisitions; only the fits are kept"""
import sys,os; sys.path[:0]=[sys.argv[3]]
import sys,os,subprocess,glob,shutil,time,numpy as np,pandas as pd
if len(sys.argv)<5:                                              # parent: one child per acquisition, memory goes back in between
    import pyarrow.parquet as pq
    L=[q for q in open(sys.argv[1]).read().split('\n') if q.strip()]
    for i in range(len(L)):
        if subprocess.call([sys.executable]+sys.argv[:4]+[str(i)]): sys.exit(2)
    for n in ('ch','pulse','meta'): pd.concat([pd.read_parquet(f'{n}_part{i}.parquet') for i in range(len(L)) if os.path.exists(f'{n}_part{i}.parquet')]).to_parquet(f'{n}_{sys.argv[2]}.parquet')
    sys.exit(0)
import wft.io as wio
from rerun.ntof.ringing import live_cm as L
import recov,statelib
E='/afs/cern.ch/user/d/dneff/bin/eosio'; b='/eos/experiment/ntof/data/x17/july_beam/runs/'
L.install(); A=[];B=[];C=[]; LIST=[q for q in open(sys.argv[1]).read().split('\n') if q.strip()]
for q in [LIST[int(sys.argv[4])]]:
    if not q.strip(): continue
    run,sub,tag=q.split(); k=f'{run}_{sub}_{tag}'; t=pd.read_parquet('camp_trig.parquet',filters=[('key','==',k)]).set_index('event_id'); t0=time.time()
    for feu in (3,4,7,8,1,2):
        n=f'Mx17_{sub}_datrun_{tag}_{feu:02d}.root'; ok=False
        for d in ('decoded_root_fa80c06','decoded_root'):
            if subprocess.call([E,'in',f'{b}{run}/{sub}/{d}/{n}','.'])==0: ok=True; break
        if not ok: print('STAGE FAILED',n); sys.exit(2)
        try: r=wio.FeuReader(n)
        except RuntimeError as e: print(k,feu,'FAILED',e); os.remove(n); continue
        ev=[];W=[];BL=[]
        for lo in range(0,r.n_entries,400):
            a=r.tree.arrays(['eventId','amplitude'],entry_start=lo,entry_stop=min(lo+400,r.n_entries),library='np')
            for e,x in zip(a['eventId'],a['amplitude']):
                if len(x)!=r.n_sample*512: continue
                X=x.reshape(-1,512); w=L.dnoise(X.astype(np.float32)); ev.append(int(e)); W.append(np.clip(np.round(w*4),0,255).astype(np.uint8)); BL.append(np.packbits(r.ref.correct(X)[1]))
        s=t.reindex(ev); ms=s.t_since_flash_ns.to_numpy(float)/1e6; ok=s.in_bunch.fillna(False).to_numpy(bool)&s.has_beam.fillna(False).to_numpy(bool)
        np.savez('s.npz',ev=np.array(ev),ms=ms,ok=ok,flash=s.is_flash.fillna(False).to_numpy(bool),bunch=s.bunch.fillna(-1).to_numpy(int),I=s.intensity_e10.to_numpy(float),w=np.array(W),lev=np.zeros(1),blocked=np.array(BL),ref=r.ref.ref,thr=r.ref.thr,never=r.ref.never)
        del W,BL; z=statelib.load('s.npz',lite=True); C.append(dict(key=k,feu=feu,nfull=r.ref.nfull,cm=float(np.sqrt(np.diag(r.ref.cov)).mean()),med=float(np.median(z['med']))))
        for c in ('ded','par'):
            if (((z['I']>=600)==(c=='ded'))&z['ok']&(z['ms']>1.5)&(z['ms']<40)).sum()<300: continue
            f=recov.fit(z,cls=c); A.append(pd.DataFrame(dict(key=k,feu=feu,cls=c,ch=np.arange(512),lnT=f['T'].astype('f4'),err=f['eT'].astype('f4'),live=f['live'],S=f['S']))); B.append(pd.DataFrame(dict(key=k,feu=feu,cls=c,bunch=f['bunch'],I=f['I'],lng=f['g'],err=f['eg'],n=f['n'])))
        os.remove(n)
    print(k,round(time.time()-t0),'s',flush=True)
if A:
    for n,x in (('ch',pd.concat(A)),('pulse',pd.concat(B)),('meta',pd.DataFrame(C))): x.to_parquet(f'{n}_part{sys.argv[4]}.parquet')
