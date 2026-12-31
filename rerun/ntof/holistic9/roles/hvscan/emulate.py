"""emulate.py FILE FEU -- take the 560 V acquisition of A, multiply the waveforms (pedestal and common mode removed) by g < 1 and add sqrt(1-g^2) of the noise of a quiet event: what a lower gain would give with the same
noise and the same cuts.  -> emu/<feu>_<g>.npz in the format of reduce.py"""
import sys,numpy as np,uproot,awkward as ak
f,feu=sys.argv[1:3]; TAG=sys.argv[3] if len(sys.argv)>3 else ''; t=uproot.open(f)['nt']; ev=t['eventId'].array(library='np').astype(np.int64); flat=t['amplitude'].array(library='ak'); n=ak.to_numpy(ak.num(flat)); full=np.bincount(n).argmax(); ok=n==full; nch=512 if full%512==0 else 448; ns=full//nch
c0=ak.to_numpy(t['channel'].array(entry_stop=1)[0])[:nch]; X=ak.to_numpy(ak.flatten(flat[ok])).reshape(-1,ns,nch); ev=ev[ok]; ts=t['timestamp'].array(library='np').astype(np.int64)[ok]; ms=ts*1e-5; new=np.r_[True,np.diff(ms)>500]; bi=np.cumsum(new)-1; dt=ms-ms[new][bi]; late=(dt>25)&(dt<90)
ped=np.median(np.median(X[late].astype(np.float32),1),0); L=np.where(late)[0]; Y=X[L].astype(np.float32)-ped; sat0=X[L]>=4090
for k in np.unique(c0//64): j=np.where(c0//64==k)[0]; Y[:,:,j]-=np.median(Y[:,:,j],2)[:,:,None]
sig=np.maximum(1.4826*np.median(np.abs(Y),(0,1)),1); strip=(c0//64)*64+63-(c0%64); nh=(Y.max(1)>6*sig).sum(1); quiet=np.where(nh<=1)[0]; rng=np.random.default_rng(int(feu)); print('late',len(L),'quiet',len(quiet))
for g in (1.,.9,.8,.7,.6,.5,.42,.35,.29,.24,.2,.16,.13,.11,.09):
    N=Y[rng.choice(quiet,len(Y))]; Z=g*Y+np.sqrt(1-g*g)*N; b=Z[:,:2].mean(1); Z-=np.where(np.abs(b)>4*sig,b,0)[:,None]; P=Z.max(1); T=Z.argmax(1); e,c=np.where(P>4*sig); W=Z[e,:,c]
    q=np.where(W>2*sig[c][:,None],W,0).sum(1); o=np.argsort(strip); z=np.zeros(len(e),np.float32)
    np.savez_compressed(f'emu/{TAG}{feu}_{g}.npz',evid=ev[L],strip=strip[o],sig=sig[o],dead=np.zeros(nch,bool),h_ev=e,h_st=strip[c],h_a=P[e,c],h_q=q,h_tp=T[e,c],h_tr=z,h_sat=sat0[L*0+np.arange(len(L))][e,:,c].any(1))
