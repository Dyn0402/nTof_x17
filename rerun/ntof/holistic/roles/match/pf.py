"""pf.py -- profile quantile times"""
import numpy as np
Q=(.05,.1,.25,.5,.75,.9,.95)
def feats(t0,P):
    c=np.cumsum(np.clip(P,0,None),1); tot=c[:,-1:]; c=c/np.maximum(tot,1e-9); c=np.c_[np.zeros(len(c)),c]; o=np.empty((len(P),len(Q)))
    for k,q in enumerate(Q):
        j=(c>=q).argmax(1); j=np.maximum(j,1); a=c[np.arange(len(c)),j-1]; b=c[np.arange(len(c)),j]; o[:,k]=60*(j-1+(q-a)/np.maximum(b-a,1e-9))
    return o+t0[:,None]
