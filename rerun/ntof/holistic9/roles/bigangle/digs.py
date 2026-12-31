"""digi12.py D|A|C NPROC NMAX [adc] [tag] -- single 12B electrons (dig/d1 for D, dig/ac1 for A and C) through digitiser + pass-2 reconstruction on clean quiet triggers of run_145 (> 26 ms). Every event with a full-gap track in the gate (|tan| < .5) and a wall hit of the arm > .1 MeV in the largest bar, whether the plastic fired or not. -> dig/out_{arm}{tag}.parquet, dig/sel_{arm}.parquet"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic5/pairs3'); from dgD import *; import pickle,time,glob,pyarrow.parquet as pq; from concurrent.futures import ProcessPoolExecutor
arm,J,NM=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); adc=float(sys.argv[4]) if len(sys.argv)>4 else ADC[arm]; TG=sys.argv[5] if len(sys.argv)>5 else ''; IA=G4[arm]; YX['D']=1.092
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/pairs2'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); import scint_cal_snap as SC; os.chdir(R)
OUTD='/media/ucla/work/ntof_pass2/holistic9/bigangle/dig/'; os.makedirs(OUTD+'tmp',exist_ok=True); os.environ['G4DIGI_OUT']=OUTD+'tmp'
def select():
    b=H5+'dig/'+('d1' if arm=='D' else 'ac1'); t=pd.read_parquet(b+'_tracks.parquet'); a=pd.read_parquet(b+'_arms.parquet'); a=a[a.arm==IA].reset_index(drop=True); tr,p,w=SC.triggers(a[['pL','pR']].to_numpy(float),a[['g0','g1','g2','g3']].to_numpy(float),arm,np.random.default_rng(29),period='prod'); a['tr']=np.asarray(tr); a['wmv']=np.asarray(w).max(1)
    t=t[(t.arm==IA)&((t.w_hi-t.w_lo)>=20)]; n=t.groupby('event').size().rename('nfull'); q=t[(t.tu.abs()<9)&(t.tv.abs()<9)].sort_values('ke',ascending=False).drop_duplicates('event').merge(a[['event','tr','wmv','wall_max','plas_max']],on='event').merge(n,on='event'); q=q[q.wall_max>=.1].sort_values('event').reset_index(drop=True)
    q['um']=q.u+q.tu*(35.1-q.w); q['vm']=q.v+q.tv*(35.1-q.w); return q,b
def main():
    s,b=select();  print(arm,'electrons with a full track',len(s),'own trigger',int(s.tr.sum()),'wall > 12 mV',int((s.wmv>12).sum()),flush=True); s=s[s.wmv>12]; m=s[['tu','tv']].abs().max(axis=1); g=lambda k,n: s[k].sample(min(n,int(k.sum())),random_state=4); s=pd.concat([g(m<.5,300),g((m>=.5)&(m<.75),400),g(m>=.75,500)]).sort_values('event'); s.to_parquet(OUTD+f'use_{arm}.parquet'); print(len(s),flush=True)
    f=pq.ParquetFile(b+'_steps.parquet'); X=[]; W=set(s.event)
    for i in range(f.num_row_groups): d=f.read_row_group(i).to_pandas(); X.append(d[(d.arm==IA)&d.event.isin(W)&(d.time<1e5)&(d.w>=35.1-GAP[arm])])
    x=pd.concat(X).sort_values(['event','trackID','time']); k=x.event.to_numpy(); Z=pickle.load(open((H5+'dig/' if arm=='D' else O)+f'overlay_{arm}{"n" if "n" in TG and arm=="D" else ""}.pkl','rb')); ev,st=Z['events'],Z['state']; pin,res,v=pins(arm); xy=1/(1+YX[arm]); print('overlay',len(ev),'v',v,'adc',adc,'t0 residuals',len(res),np.percentile(res,[16,50,84]).round(1),flush=True); js=[]
    for q in s.itertuples():
        rng=np.random.default_rng([dict(A=1,C=2,D=4)[arm],291229,int(q.event)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(k,[q.event,q.event+1])
        if i<j: js.append(dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=adc,xy_split=xy,v_true=v,seed=int(rng.integers(1<<31)),truth=dict(event=int(q.event),ov=int(o['eid']))))
    install(arm); t=time.time()
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=8))
    if 'error' not in r: r['error']=None
    r[['event','ov','cand','error']].to_parquet(OUTD+f'out_{arm}.parquet'); print('done',len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t))
if __name__=='__main__': main()
