"""live.py -- common mode of a DREAM plane when part of its channels are blocked after the flash (chamber D, role dwave).

A blocked channel shows neither signal nor the common pick-up: its sample-to-sample noise is ~2 ADC, against 6-90 ADC when it
works.  The plain 64-channel median follows the blocked channels as soon as they are the majority of a block, and leaves the full
common oscillation (rms ~100 ADC, 2.8 MHz) on the working channels.  Here the state of every channel is measured in every event."""
import numpy as np
CNS=64; NMIN=8
def dnoise(A):
    return np.diff(A,2,axis=-2).std(axis=-2)/np.sqrt(6)
class Ref:
    """per file: state threshold, pedestal, noise and block-to-block covariance, from the events in which a channel works"""
    def __init__(s,A):
        N,ns,nc=A.shape; s.wn=dnoise(A); s.ref=np.percentile(s.wn,80,axis=0); s.thr=np.maximum(.2*s.ref,3.5); s.never=s.ref<5.0
        L=(s.wn>s.thr); s.full=L[:,~s.never].mean(1)>.97; X=A[s.full]; s.nfull=len(X)
        s.ped=np.median(X,(0,1)); X=X-s.ped; c=np.median(X.reshape(len(X),ns,nc//CNS,CNS),3); R=X-np.repeat(c,CNS,2)
        off=np.median(R,(0,1)); s.ped=s.ped+off; R=R-off; s.noise=1.4826*np.median(np.abs(R),(0,1))
        q=c.reshape(-1,nc//CNS); q=q[np.abs(q).max(1)<1000]; s.mu=np.median(q,0); s.cov=np.cov(q.T)
    def live(s,X):
        w=dnoise(X); return (w>s.thr)&~s.never
    def correct(s,X,beta=None):
        """X (ns,512) pedestal subtracted -> (W, live, n_blocked, info).  No blocked channel: the plain block median."""
        ns,nc=X.shape; nb=nc//CNS; l=s.live(X); blocked=~l&~s.never; n=int(blocked.sum())
        B=X.reshape(ns,nb,CNS); c=np.median(B,2)
        if n==0: return X-np.repeat(c,CNS,1),l,0
        have=np.zeros(nb,bool); bl=blocked.reshape(nb,CNS); lb=l.reshape(nb,CNS)
        for b in range(nb):
            if not bl[b].any(): have[b]=True
            elif lb[b].sum()>=NMIN: c[:,b]=np.median(B[:,b,lb[b]],1); have[b]=True
        if not have.all():
            if have.any():
                h=np.flatnonzero(have); m=np.flatnonzero(~have); K=s.cov[np.ix_(m,h)]@np.linalg.inv(s.cov[np.ix_(h,h)]+30*np.eye(len(h)))
                c[:,m]=s.mu[m]+(c[:,h]-s.mu[h])@K.T
            else: c[:]=0
        W=X-np.repeat(c,CNS,1); W[:,blocked]=0
        return W,l,n
