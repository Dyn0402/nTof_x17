"""reduce.py ROOTFILE OUT.npz -- one FEU file of one acquisition -> strip peaks.  Uniform for all runs (the stored hits come from different hit-finder versions).
ped = median over late events of the per-event sample median; common mode = median of the 64 channels of a chip in every sample; noise = 1.48 MAD of the residual.
Kept: every strip with peak > 4 sigma (strip order of the chamber), with peak [ADC], sum over samples above 2 sigma, sample of the peak, of the half-height rise and fall, saturation flag."""
import sys,numpy as np,uproot
def run(f,out):
    t=uproot.open(f)['nt']; ev=t['eventId'].array(library='np').astype(np.int64); ts=t['timestamp'].array(library='np').astype(np.int64)
    flat=t['amplitude'].array(library='ak'); import awkward as ak
    n=ak.to_numpy(ak.num(flat)); full=np.bincount(n).argmax(); ok=n==full; ns=full//512; nch=512
    if full%512: nch=448; ns=full//448        # connector 8 not read
    c0=ak.to_numpy(t['channel'].array(entry_stop=1)[0])[:nch]; assert len(np.unique(c0))==nch and full==ns*nch,(full,ns,nch)
    X=ak.to_numpy(ak.flatten(flat[ok])).reshape(-1,ns,nch); del flat
    # one channel map for all events (checked on the first one)
    ev,ts=ev[ok],ts[ok]; ms=ts*1e-5; new=np.r_[True,np.diff(ms)>500]; bi=np.cumsum(new)-1; dt=ms-ms[new][bi]
    late=(dt>25)&(dt<90)
    if late.sum()<100: late=np.ones(len(ev),bool)
    m=np.median(X[late][:1500].astype(np.float32),1); ped=np.median(m,0); raw=1.4826*np.median(np.abs(m-ped),0)
    raw1=np.std(X[late][:1500,0].astype(np.float32),0)
    # strip order: all connectors inverted
    strip=(c0//64)*64+63-(c0%64)
    dead=raw1<max(8,.12*np.median(raw1)); chips=[np.where(c0//64==k)[0] for k in np.unique(c0//64)]
    S=dict(ev=[],st=[],a=[],q=[],tp=[],tr=[],tf=[],sat=[],pre=[]); sig=None; cmr=np.zeros((len(ev),8),np.float32); nblk=np.zeros(len(ev),np.int16)
    def corr(lo,hi):
        R=X[lo:hi]; sat=(R>=4090); Y=R.astype(np.float32)-ped
        for j,k in enumerate(chips):
            g=k[~dead[k]]; 
            if len(g)<8: continue
            cm=np.median(Y[:,:,g],2); Y[:,:,k]-=cm[:,:,None]; cmr[lo:hi,j]=cm.std(1)
        b=Y[:,:2].mean(1); 
        return Y,sat,b
    ix=np.where(late)[0][:600]; lo,hi=ix[0],ix[-1]+1; Y,_,_=corr(lo,min(hi,lo+1500)); Y=Y[late[lo:min(hi,lo+1500)]]; sig=1.4826*np.median(np.abs(Y-np.median(Y,(0,1))),(0,1)); del Y
    sig=np.maximum(sig,1.); 
    for lo in range(0,len(ev),500):
        hi=min(lo+500,len(ev)); Y,sat,b=corr(lo,hi); sh=np.abs(b)>4*sig; Y-=np.where(sh,b,0)[:,None,:]
        blk=(np.diff(X[lo:hi].astype(np.float32),axis=1).std(1)<.25*sig*1.4)&~dead; nblk[lo:hi]=blk.sum(1)
        P=Y.max(1); T=Y.argmax(1); e,c=np.where((P>4*sig)&~dead); p=P[e,c]; tp=T[e,c]; W=Y[e,:,c]; s=np.arange(ns)
        q=np.where(W>2*sig[c][:,None],W,0).sum(1); ab=W>.5*p[:,None]
        # half height crossings around the peak
        l=np.where((s[None]<=tp[:,None])&~ab,s[None],-1).max(1); r=np.where((s[None]>=tp[:,None])&~ab,s[None],ns).min(1)
        i=np.arange(len(p)); l0=np.maximum(l,0); tr=np.where(l>=0,l0+(.5*p-W[i,l0])/np.maximum(W[i,np.minimum(l0+1,ns-1)]-W[i,l0],1e-3),-1)
        S['ev'].append((lo+e).astype(np.int32)); S['st'].append(strip[c].astype(np.int16)); S['a'].append(p); S['q'].append(q); S['tp'].append(tp.astype(np.int8)); S['tr'].append(tr.astype(np.float32)); S['tf'].append(r.astype(np.int8)); S['sat'].append(sat[e,:,c].any(1)); S['pre'].append(sh[e,c])
    S={k:np.concatenate(v) for k,v in S.items()}; o=np.argsort(strip); 
    np.savez_compressed(out,evid=ev,ts=ts,dt=dt,burst=bi,nblk=nblk,ns=ns,strip=strip[o],sig=sig[o],dead=dead[o],raw1=raw1[o],ped=ped[o],cmr=cmr,nbad=(~ok).sum(),**{'h_'+k:v for k,v in S.items()})
    return len(ev),ns,nch,int(dead.sum()),float(np.median(sig)),len(S['a'])/len(ev)
if __name__=='__main__':
    import time; T=time.time(); print(sys.argv[2],run(*sys.argv[1:3]),round(time.time()-T,1),'s',flush=True)
