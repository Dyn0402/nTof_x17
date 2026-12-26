"""feat.py PART NPART -- per track, from the stage-2 candidates (fitted charge profile, 60 ns bins; no waveforms): compactness f and centroid of the
densest 180 ns (close/blob.py), and the 5-95 % charge times (match/pf.py), per view.  All four arms, all 543 sub-runs. -> cache/feat/<run>_<sub>.parquet"""
import sys,os,glob,time,numpy as np,pandas as pd
Q=(.05,.1,.25,.5,.75,.9,.95); S2='/media/ucla/work/ntof_pass2/stage2'; NQ=[f'q{int(v*100)}' for v in Q]
def feats(t0,pr,n=3):
    L=np.fromiter((len(p) for p in pr),int,len(pr)); m=max(L.max(),20)+n; P=np.zeros((len(pr),m)); k=np.arange(m)[None]<L[:,None]; P[k]=np.concatenate([np.asarray(p,float) for p in pr]); P=np.clip(np.nan_to_num(P),0,None)
    s=P.sum(1); C=np.c_[np.zeros(len(P)),np.cumsum(P,1)]; W=C[:,n:]-C[:,:-n]; j=W.argmax(1); r=np.arange(len(P)); c=W[r,j]; f=np.where(s>0,c/np.maximum(s,1e-9),np.nan)
    t=(np.arange(m)+.5)[None]*P; T=np.c_[np.zeros(len(P)),np.cumsum(t,1)]; tc=(T[r,j+n]-T[r,j])/np.maximum(c,1e-9)*60+t0
    U=np.cumsum(P[:,:20],1); U=np.c_[np.zeros(len(U)),U/np.maximum(U[:,-1:],1e-9)]; o=np.empty((len(P),len(Q)))
    for i,q in enumerate(Q): b=np.maximum((U>=q).argmax(1),1); a0=U[r,b-1]; a1=U[r,b]; o[:,i]=60*(b-1+(q-a0)/np.maximum(a1-a0,1e-9))
    return f,tc,o+t0[:,None]
def one(run,sub):
    R=[]
    for a in 'ABCD':
        for f in sorted(glob.glob(f'{S2}/{run}/{sub}/{a}/*.candidates.parquet') or glob.glob(f'{S2}/run104_D_L1/{run}/{sub}/{a}/*.candidates.parquet')):   # D of run_104 was reconstructed separately
            c=pd.read_parquet(f,columns=['event_id','plane','t0','q_profile','track_id','ftst','q_sum'],filters=[('track_id','>=',0)]); c=c[c.q_profile.notna()]
            if not len(c): continue
            w,tc,o=feats(c.t0.to_numpy(float),c.q_profile.to_numpy()); d=c[['event_id','track_id','plane','ftst','t0','q_sum']].copy(); d['f']=w; d['tc']=tc
            for i,n in enumerate(NQ): d[n]=o[:,i]
            K=['event_id','track_id']; x,y=(d[d.plane==p].drop_duplicates(K).set_index(K).drop(columns='plane').add_prefix(p+'_') for p in 'xy'); z=x.join(y,how='outer').reset_index(); z['arm']=a; z['tag']=os.path.basename(f)[len(run+'_'+sub)+1:].split(f'_{a}.cand')[0]; R.append(z)
    if not R: return 0
    R=pd.concat(R,ignore_index=True)
    for c in R.columns:
        if R[c].dtype=='float64': R[c]=R[c].astype('float32')
    for c in ('arm','tag'): R[c]=R[c].astype('category')
    os.makedirs('cache/feat',exist_ok=True); R.to_parquet(f'cache/feat/{run}_{sub}.parquet',index=False); return len(R)
if __name__=='__main__':
    L=sorted({(p.split('/')[-2],p.split('/')[-1]) for p in glob.glob(S2+'/run_*/*') if os.path.isdir(p)}); p,q=int(sys.argv[1]),int(sys.argv[2])
    for r,s in L[p::q]:
        if os.path.exists(f'cache/feat/{r}_{s}.parquet'): continue
        t=time.time(); print(r,s,one(r,s),round(time.time()-t,1),flush=True)
