"""hits.py PART NPART -- scintillator hits of arms A, C, D (wall > 8 mV, plastic > 60 mV) from -1000 to +1000 ns around the trigger, and the +100 us control, for every event with a gated track in A, C or D.
Re-timing as in match/flags3.py (bunch jitter, channel offset and bunch offset; bunch values recomputed from the trigger's own hits).  -> cache/h/<sub>.parquet: ev, arm, det (0 wall 1 plastic), ch, mv, x [ns], ctl"""
import sys,glob,os,json,numpy as np,pandas as pd,pyarrow.parquet as pq
H='/media/ucla/work/ntof_pass2/holistic/match/'; REPO='/home/dylan/PycharmProjects/nTof_x17'; C2='/media/ucla/work/ntof_pass1/context_r2'; OUTP='/media/dylan/data/x17/sept26_prelim'
F=json.load(open(REPO+'/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; FM=np.zeros((8,9))
for i,t in enumerate(['WALA','WALB','WALC','WALD','PSSA','PSSB','PSSC','PSSD']):
    for k,v in F[t].items(): FM[i,int(k)]=v
def one(s):
    e=pd.concat([pd.read_parquet(f,columns=['eventId','bunch','t_pred_ns','is_flash']).assign(ntof_run=int(f.split('_')[-2])) for f in glob.glob(f'{H}slimev/{s}_2*_events.parquet')],ignore_index=True)
    e=e[e.is_flash==0].sort_values('eventId').reset_index(drop=True); O=pd.read_parquet(f'{H}flags3/off_{s}.parquet')
    sl=f'/slim/ntof_hits_{s}.parquet'; sl=C2+sl if os.path.exists(C2+sl) else OUTP+sl
    h=pd.read_parquet(sl,columns=['eventId','det','detn','dt_ns','amp','is_control'],filters=[('det','in',[0,2,3,4,6,7])])
    k=pq.read_table(f'cache/k/{s}.parquet',columns=['ev','gated']).to_pandas(); want=np.unique(k.ev[k.gated]); h=h[h.eventId.isin(want)]
    ix=np.searchsorted(e.eventId.values,h.eventId.values); ok=(ix<len(e)); ix=np.minimum(ix,len(e)-1); ok&=e.eventId.values[ix]==h.eventId.values; h=h[ok]; ix=ix[ok]
    d=h.det.values.astype(int); n=h.detn.values.astype(int); mv=h.amp.values*FM[d,n]; m=mv>np.where(d<4,8,60); d,n,mv,ix,h=d[m],n[m],mv[m],ix[m],h[m]
    key=O.ntof_run.to_numpy('int64')*100000+O.bunch.to_numpy('int64'); o=np.argsort(key); bk=e.ntof_run.to_numpy('int64')*100000+e.bunch.to_numpy('int64'); j=o[np.minimum(np.searchsorted(key[o],bk),len(o)-1)]; assert (key[j]==bk).all()
    J=np.zeros((len(O),64)); G=np.zeros(64)
    for c in range(64):
        if f'J{c}' in O: J[:,c]=np.nan_to_num(O[f'J{c}'].to_numpy(float)); G[c]=O[f'G{c}'].iloc[0]
    ch=d*8+n-1; r=j[ix]; x=h.dt_ns.to_numpy(float)+J[r,ch]-G[ch]-O.bo.to_numpy()[r]
    q=pd.DataFrame(dict(ev=h.eventId.to_numpy('int32'),arm=np.array(list('ABCD'))[d%4],det=(d>=4).astype('int8'),ch=n.astype('int8'),mv=mv.astype('f4'),x=x.astype('f4'),ctl=h.is_control.to_numpy('int8'))); q.to_parquet(f'cache/h/{s}.parquet',index=False); return len(q)
if __name__=='__main__':
    p,n=map(int,sys.argv[1:3]); os.makedirs('cache/h',exist_ok=True)
    for i,f in enumerate(sorted(glob.glob('cache/k/*.parquet'))):
        s=os.path.basename(f)[:-8]
        if i%n!=p or os.path.exists(f'cache/h/{s}.parquet'): continue
        r=one(s)
        if i%40==p: print(i,s,r,flush=True)
