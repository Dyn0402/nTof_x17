"""ptfetch.py -- waveforms of A's recorded X-ray points (f>=0.85 in both views, other leg f<0.8, beam, closer than 150 mm to the electron and > 14 mm from it in both views, so that the strips can be cut out) -> pt_A.npz, pt_A.parquet"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); from fetch import *; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'
AR,NM=(sys.argv[1],int(sys.argv[2])) if len(sys.argv)>2 else ('A',100)
if __name__=='__main__':
    b=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/close/blobs.parquet'); a=b[(b['sample']=='beam')&(b.arm==AR)&(abs(b.x-b.xo)>14)&(abs(b.y-b.yo)>14)&(b.s<150)]; print('points',(b.arm==AR).sum(),'separated in both views',len(a)); a=a.sample(min(220,len(a)),random_state=1).reset_index(drop=True); a['subrun']=[None]*len(a)
    p=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/close/pairb_beam.parquet'); p=p[p.arm==AR].drop_duplicates(['tag','event_id']).set_index(['tag','event_id']); a=a.drop(columns=['subrun']).join(p[['subrun','track_id1','f1','f2','x_p01','x_p02','y_p01','y_p02','x_t01','x_t02','y_t01','y_t02','x_ftst','x_q_sum1','x_q_sum2','q_total1','q_total2']],on=['tag','event_id'])
    reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False).drop_duplicates('tag').set_index('tag').eos_dir; js=[(reg[r.tag],r.run,r.subrun,r.tag,AR,r.event_id) for r in a.itertuples()]; t=time.time()
    import pickle,os; os.makedirs(O+'pt_cache',exist_ok=True); R=[None]*len(js); m=0
    for i in range(min(NM,len(js))):                 # one process, one file per point, so a stop loses nothing
        c=f'{O}pt_cache/{'' if AR=='A' else AR}{js[i][3]}_{js[i][5]}.pkl'
        if not os.path.exists(c):
            try: r=get(js[i])
            except Exception as x: r=None; print(js[i][3],js[i][5],'failed:',repr(x)[:150],flush=True)
            if r is None: continue
            pickle.dump(r,open(c,'wb'))
        R[i]=pickle.load(open(c,'rb')); m+=1
        if m%10==0: print(m,'%.0f s'%(time.time()-t),flush=True)
    ok=np.array([r is not None and all(x is not None for x in r) for r in R]); print('complete',ok.sum(),'of',len(ok),'%.0f s'%(time.time()-t)); a=a[ok].reset_index(drop=True); R=[r for r,o in zip(R,ok) if o]; a.to_parquet(O+f'pt_{AR}.parquet'); np.savez_compressed(O+f'pt_{AR}.npz',W=np.array([[r[0][0],r[1][0]] for r in R]),noise=np.array([[r[0][1],r[1][1]] for r in R]))
