"""overlay.py A|C NPROC -- all quiet triggers of run_145 stat090_0000 tag 000 at >= 20 ms (match/flags3), each reconstructed WITHOUT any added signal.  Triggers that already hold a track passing the cuts are removed; the others stay, also those with an unpaired candidate (csv: ncand). -> overlay_{arm}.pkl (clean triggers + digitiser state), overlay_{arm}.csv (all)"""
from dgc import *; import pickle; from concurrent.futures import ProcessPoolExecutor
arm,J=sys.argv[1],int(sys.argv[2]); f=pd.read_parquet(P+f'/holistic/match/flags3/{RUN}_{SUB}.parquet',columns=['eventId','t_ns']).set_index('eventId').t_ns/1e6
ov=DG.Overlay(arm,RUN,SUB,TAG,n_max=10**6); st=ov.state(); n0=len(ov.events); E=[e for e in ov.events if f.get(e['eid'],0)>=20]; print(arm,'quiet',n0,'at >= 20 ms',len(E),flush=True)
def job(o):
    W={p:DG._cns(np.clip(o[p],None,DG.ADC_RAIL)-DG._ST['ped'][p][None,:]).T for p in 'xy'}
    r=DG.reco_event(o['eid'],W,dict(x=o['ftst_x'],y=o['ftst_y'])); c=json.loads(r['cand']) if r else []
    return dict(eid=o['eid'],ncand=len(c),ntrk=len(tr(r['cand'])) if r else 0,ngood=len(good(r['cand'])) if r else 0,ng_view=sum(bool(z.get('track_gated')) for z in c))
if __name__=='__main__':
    install(arm); fc=O+f'overlay_{arm}.csv'
    if os.path.exists(fc): T=pd.read_csv(fc)
    else:
        with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: T=pd.DataFrame(ex.map(job,E,chunksize=8))
        T['ms']=T.eid.map(f); T.to_csv(fc,index=False)
    use=set(T[T.ngood==0].eid); C=[e for e in E if e['eid'] in use]
    print(arm,'any candidate %.4f, two-view track %.4f, good track %.4f; used (no good track) %d'%((T.ncand>0).mean(),(T.ntrk>0).mean(),(T.ngood>0).mean(),len(C)))
    pickle.dump(dict(events=C,state=st),open(O+f'overlay_{arm}.pkl','wb'))
