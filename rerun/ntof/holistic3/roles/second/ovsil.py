"""ovsil.py A|C NPROC [nmax] -- triggers of B or D alone (no A, no C trigger), 25-76 ms, five file tags of runs 116, 145, 156, ANY number of hits, reconstructed without added signal; those with a good track are removed (they are the random subtraction)
-> s9/ov_{arm}.csv (all), s9/ov_{arm}_{k}.pkl (events with >= 1 candidate and no good track, digitiser state)"""
import os,sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/second'); from dgc4 import *; import pickle,time; from concurrent.futures import ProcessPoolExecutor
S2='/media/ucla/work/ntof_pass2/holistic3/second/s9/'; arm,J=sys.argv[1],int(sys.argv[2]); NM=int(sys.argv[3]) if len(sys.argv)>3 else 1500; CS='/media/ucla/work/ntof_pass2/holistic2/csecond/runs/'
TG=[('run_116','stat090_0022','260801_15H16_006',CS),('run_116','stat090_0022','260801_15H16_008',CS),('run_145','stat090_0000','260805_14H06_000',P+'/overlay_runs/'),('run_156','stat090_0000','260808_08H26_002',CS),('run_156','stat090_0000','260808_08H26_005',CS)]
def job(o):
    W={p:DG._cns(np.clip(o[p],None,DG.ADC_RAIL)-DG._ST['ped'][p][None,:]).T for p in 'xy'}
    try: r=DG.reco_event(o['eid'],W,dict(x=o['ftst_x'],y=o['ftst_y']))
    except Exception as e: return dict(eid=o['eid'],err=repr(e)[:100],ncand=0,ntrk=0,ngood=0)
    c=json.loads(r['cand']) if r and r.get('cand') else []; return dict(eid=o['eid'],ncand=len(c),ntrk=len(tr(r['cand'])) if c else 0,ngood=len(good(r['cand'])) if c else 0,cand=r['cand'] if c else None)
def main():
    from sept26_prelim_analysis import pass1_tracks as p1; from ntof_tracking import wft_beam as WB
    t0=time.time(); install(arm); T=p1.read_triggers(['tag','event_id','trig_A','trig_B','trig_C','trig_D','t_since_flash_ns']); T=T[T.tag.isin([x[2] for x in TG])]; b=lambda k:T['trig_'+k].astype('boolean').fillna(False).astype(bool); T=T[(b('B')|b('D'))&~b('A')&~b('C')&T.t_since_flash_ns.astype(float).between(25e6,76e6)]; out=[]
    for k,(run,sub,tag,base) in enumerate(TG):
        ov=DG.Overlay(arm,run,sub,tag,max_hits=10**9,n_max=10**6); st=ov.state(); ids=set(T[T.tag==tag].event_id.astype(int)); E=[e for e in ov.events if e['eid'] in ids]; del ov; n=len(E); rng=np.random.default_rng(3); E=[E[i] for i in sorted(rng.permutation(n)[:NM])]
        with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: R=pd.DataFrame(ex.map(job,E,chunksize=8))
        R['k'],R['run'],R['tag']=k,run,tag; out.append(R); use=set(R[(R.ncand>0)&(R.ngood==0)].eid); pickle.dump(dict(events=[e for e in E if e['eid'] in use],state=st),open(S2+f'ov_{arm}_{k}.pkl','wb')); print(arm,run,tag,'B/D alone',n,'used',len(E),'candidate %.4f two-view %.4f good %.4f'%((R.ncand>0).mean(),(R.ntrk>0).mean(),(R.ngood>0).mean()),'overlays with candidate, no good track',len(use),'errors',R.err.notna().sum() if 'err' in R else 0,'%.0f s'%(time.time()-t0),flush=True)
    pd.concat(out).to_csv(S2+f'ov_{arm}.csv',index=False)
if __name__=='__main__': main()
