"""live_cm.py -- waveforms of a chamber whose channels are partly BLOCKED after the flash (chamber D; option, off by default).

After the n_TOF flash a DREAM channel is blocked for 2-28 ms: it shows neither signal nor the common pick-up, and its sample-to-
sample noise falls to ~2 ADC (6-90 ADC when it works).  This breaks two steps of wft.io.FeuReader on chamber D:
  * the 64-channel median follows the blocked channels once they are the majority of a block.  The working channels then keep the
    whole common oscillation (rms ~100 ADC, 2.8 MHz), and the seeder makes tracks of it;
  * pedestal and noise come from the first 300 events.  In a channel that is blocked in most of them the noise is 2-4 times too
    small and the pedestal is off by up to 150 ADC, at every time after the flash.
install() makes every FeuReader
  1. judge the state of each channel in each event (rms of the second difference against 0.2 x its working value);
  2. take pedestal, noise and the coupling beta to the block median from the events in which the plane works (n_ref events read);
  3. take the common mode from the working channels, and predict it from the other blocks (their measured covariance) in a block
     with fewer than NMIN working channels;
  4. remove two further waveforms shared by the ~50 noisy channels of a view (median over the group of residual / fixed pattern);
     their noise falls from 60-80 to ~15 ADC, that of the other channels;
  4b. (AC = True, --ringing live_cm_ac, for A and C) refit the coupling to the common mode in every event, see refit().  The limit of step 1 is
     then scaled with the pick-up of the event: the pick-up of C x is weak in 5-7 % of the triggers and the fixed limit calls them blocked;
  3b. subtract beta x common mode (beta is fixed per file, so no charge of the event enters it) and set blocked channels to 0.
The blocked channels of each event are kept in rdr.blocked[eventId] (bool 512).  blocked_windows() marks them 'missing' in the fit
windows, so that the fit censors them (unknown charge, not zero charge)."""
from __future__ import annotations
import numpy as np
CNS, NMIN, N_REF, RATIO, FLOOR, LOW = 64, 8, 1500, 0.2, 3.5, 3.0
GRP, NTMPL, NGRP = 1.6, 2, 7
AC = False                                        # the variant for A and C, --ringing live_cm_ac: state limit scaled with the pick-up of the event, refit(), no template from < NGRP channels
AC_F, AC_FLOOR = 0.25, 3.2                        # AC: blocked below max(AC_F x pick-up of the event x working noise, AC_FLOOR ADC); a blocked channel has 1.8 +- 0.3 ADC
AC_GATE, AC_NB = 3, 4                             # only in a view with at least 3 channels below -5 sigma; neighbours used for a channel with signal
NFULL = 25                                        # events with a working plane that the reference needs (test: 30 are enough, 15 are not)
def dnoise(X): return np.diff(X,2,axis=-2).std(axis=-2)/np.sqrt(6)
def refit(W,c,bad,noise):
    """The ringing of A and C couples to each channel with a factor that differs a little from pulse to pulse, so beta of the file leaves a rest.
    Per block, the rest is fitted to the common mode c (n_sample, n_block) in the working channels and subtracted, as deflect.py does.  A channel
    that may carry signal (above 5 sigma, and its neighbours) takes the median of the clean channels within AC_NB instead of its own fit."""
    z=W/noise
    if ((z.min(0)<-5)&~bad).sum()<AC_GATE: return W
    W=W.copy()
    for k in range(W.shape[1]//CNS):
        sl=slice(k*CNS,(k+1)*CNS); ok=~bad[sl]; q=c[:,k]; cc=float(q@q)
        if ok.sum()<NMIN or cc<1e-6: continue
        w=W[:,sl]; nz=noise[sl]; d=q@w/cc; r=(w-np.outer(q,d))/nz; zz=w/nz; f=(r.max(0)>5)|((zz.max(0)>5)&(zz.min(0)>-3))
        g=f.copy(); g[1:]|=f[:-1]; g[:-1]|=f[1:]; clean=np.flatnonzero(~g&ok)
        for ch in np.flatnonzero(g&ok):
            if len(clean)<NMIN: d[ch]=0; continue
            n=clean[np.abs(clean-ch)<=AC_NB]; d[ch]=np.median(d[n if len(n)>=2 else clean[np.argsort(np.abs(clean-ch))[:4]]])
        W[:,sl]=np.where(ok,w-np.outer(q,d),w)
    return W
class Ref:
    def __init__(s,A):
        """A (n_event, n_sample, 512) raw samples"""
        N,ns,nc=A.shape; nb=nc//CNS; wn=dnoise(A); s.ref=np.percentile(wn,80,axis=0); s.thr=np.maximum(RATIO*s.ref,FLOOR); s.never=s.ref<5.0
        L=wn>s.thr; full=L[:,~s.never].mean(1)>.97; s.wmed=None
        if AC and full.sum()>=NFULL:                          # limit scaled with the pick-up of the event: s.wmed = working noise of the channel
            for _ in range(2): s.wmed=np.median(wn[full],0); full=s.low(wn)[:,~s.never].mean(1)<.03
        s.nfull=int(full.sum())
        if s.nfull<NFULL: raise RuntimeError(f'live_cm: only {s.nfull} events with a working plane (need {NFULL}); keep the pass-2 result of this acquisition and drop D before 26 ms')
        X=A[full].astype(np.float32); s.ped=np.median(X,(0,1)); X-=s.ped
        s.beta=np.ones(nc,np.float32)
        for _ in range(2):                                    # offset, coupling
            c=np.median(X.reshape(len(X),ns,nb,CNS),3); C=np.repeat(c,CNS,2); R=X-s.beta*C
            off=np.median(R,(0,1)); s.ped=s.ped+off; X-=off
            s.beta=np.median((X*C).sum(1)/np.maximum((C*C).sum(1),1.),0).astype(np.float32)
        R=X-s.beta*C; s.noise=np.maximum(1.4826*np.median(np.abs(R),(0,1)),1e-3).astype(np.float32); s.ped=s.ped.astype(np.float32)
        s.tmpl=[]; s.G=np.flatnonzero((s.noise>GRP*np.median(s.noise[~s.never]))&~s.never&(s.noise<200))   # noisy group
        if len(s.G)>=20:                                      # two templates common to the group, fixed pattern V per file
            Y=R[:,:,s.G].copy()
            for _ in range(NTMPL):
                n=1.4826*np.median(np.abs(Y),(0,1)); _,_,vt=np.linalg.svd((np.clip(Y,-5*n,5*n)/n).reshape(-1,len(s.G))[:40000],full_matrices=False)
                V=(vt[0]*n).astype(np.float32); k=np.abs(vt[0])>.4*np.abs(vt[0]).max()
                if AC and k.sum()<2*NGRP: break               # one or two channels: no common pattern
                s.tmpl.append((V,k)); Y-=np.median(Y[:,:,k]/V[k],2)[...,None]*V
            s.noise[s.G]=np.maximum(1.4826*np.median(np.abs(Y),(0,1)),1e-3)
        q=c.reshape(-1,nb); q=q[np.abs(q).max(1)<1000]; s.mu=np.median(q,0); s.cov=np.cov(q.T)
    def low(s,w):
        """AC state test: True where the noise w (..., 512) says blocked"""
        a=np.clip(np.percentile(w[...,~s.never]/s.wmed[~s.never],95,axis=-1),0,1)[...,None]; return w<np.maximum(AC_F*a*s.wmed,AC_FLOOR)
    def correct(s,raw):
        """raw (n_sample,512) -> (W, blocked mask)"""
        X=raw.astype(np.float32)-s.ped; ns,nc=X.shape; nb=nc//CNS; w=dnoise(X); bad=~(w>s.thr) if s.wmed is None else s.low(w)|s.never; blocked=bad&~s.never
        B=X.reshape(ns,nb,CNS); c=np.median(B,2)
        if blocked.any():
            lb=(~bad).reshape(nb,CNS); bl=blocked.reshape(nb,CNS); have=np.zeros(nb,bool)
            for b in range(nb):
                if not bl[b].any(): have[b]=True
                elif lb[b].sum()>=NMIN: c[:,b]=np.median(B[:,b,lb[b]],1); have[b]=True
            m,h=np.flatnonzero(~have),np.flatnonzero(have)
            if len(m) and len(h): c[:,m]=s.mu[m]+(c[:,h]-s.mu[h])@(s.cov[np.ix_(m,h)]@np.linalg.inv(s.cov[np.ix_(h,h)]+30*np.eye(len(h)))).T
            elif len(m): c[:,m]=0
        W=X-s.beta*np.repeat(c,CNS,1)
        if s.tmpl:
            g=~bad[s.G]; Y=W[:,s.G]
            for V,k in s.tmpl:
                j=k&g
                if j.sum()<NGRP: blocked[s.G]|=g; break        # too few working channels to measure the template: censored
                Y=Y-np.median(Y[:,j]/V[j],1)[:,None]*V
            W[:,s.G]=Y
        if AC: W=refit(W,c,bad,s.noise)
        if blocked.any(): blocked|=~bad&(np.median(W,0)<-LOW*s.noise)      # just released, baseline still low: censored as well
        W[:,blocked]=0
        return W,blocked
_CACHE={}
def install():
    from wft import io as wio
    if wio.CM_MASK>0: raise RuntimeError('live_cm assumes CM_MASK = 0')
    init0=wio.FeuReader.__init__
    def init(self,path,n_ped=wio.N_PED_EVENTS):
        init0(self,path,n_ped)
        if path not in _CACHE:
            a=self.tree.arrays(['amplitude'],entry_stop=min(N_REF,self.n_entries),library='np')['amplitude']
            _CACHE[path]=Ref(np.stack([x.reshape(-1,512) for x in a if len(x)==self.n_sample*512]).astype(np.float32))
        self.ref=_CACHE[path]; self.ped,self.noise=self.ref.ped,self.ref.noise; self.blocked={}
    def iter_events(self,wanted=None,with_raw=False):
        idx=(np.where(np.isin(self.event_ids,np.fromiter(wanted,dtype=np.int64)))[0] if wanted is not None else np.arange(self.n_entries))
        for lo in range(0,len(idx),wio.CHUNK):
            blk=idx[lo:lo+wio.CHUNK]; arr=self.tree.arrays(['eventId','amplitude','ftst'],entry_start=int(blk[0]),entry_stop=int(blk[-1])+1,library='np')
            for i in blk:
                j=i-int(blk[0]); a=arr['amplitude'][j]; e=int(arr['eventId'][j])
                if len(a)!=self.n_sample*512: self.incomplete[e]=len(a)//512; continue
                W,b=self.ref.correct(a.reshape(-1,512)); self.blocked[e]=b
                yield (e,int(arr['ftst'][j]),W.T,np.asarray(a,dtype=np.int16).reshape(-1,512).T) if with_raw else (e,int(arr['ftst'][j]),W.T)
    wio.FeuReader.__init__=init; wio.FeuReader.iter_events=iter_events

# ---- seeding and fit windows of ntof_tracking.wft_beam -------------------------------------------------------------
NSIG, NSIG_NB, GAP_BRIDGE = 5.0, 3.5, 4            # hit threshold (3.5 for the direct neighbours of a hit); blocked runs of at most GAP_BRIDGE strips are bridged like dead strips
SUPPORT = True                                     # refuse fits that lie on blocked strips only, see supported()
def supported(P,fit,gap=28.,n=2,lo=3.5,hi=5.,edge=2.):
    """False when the fitted column of one view crosses blocked strips and its working strips do not show the track.

    Charge on blocked strips is free in the fit, so a fit can slide into a blocked region where nothing speaks against it.  Asked for:
    n working strips above lo sigma, one of them above hi sigma, within `edge` mm of the column (p0 to p0 + gap tan).  Windows
    without a blocked strip in the column are never touched."""
    m=P.get('missing') if isinstance(P,dict) else None
    if m is None: return True
    from wft import model as wm
    pos=np.asarray(P['pos'],float); t=float(fit.tan_theta); c=np.abs(pos-(float(fit.p0)+gap/2*t))<=gap/2*abs(t)+edge; miss=np.asarray(m,bool).all(1)
    if not (c&miss).any(): return True
    W=np.asarray(P['W'],float); nz=np.maximum(np.asarray(P['noise'],float),3.); z=W.max(1)/nz; z=z[c&~miss&(W.min(1)/nz>-5)]
    return bool((z>lo).sum()>=n and (z>hi).any())
def hits(cfg,tag,feus,blocked):
    """the analyser's hit table, made from the corrected waveforms (peak or 3-sample sum above 5 sigma of the working noise)"""
    import pandas as pd
    from wft import io as wio
    out=[]; pm=wio.strip_position_map(cfg)
    for feu in feus:
        o=np.argsort(pm[feu]); o=o[np.isfinite(pm[feu][o])]
        f=[f for f in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,feu) if wio.file_tag(f)==tag]
        if not f: continue
        r=wio.FeuReader(f[0]); nz=r.noise.astype(float); ev=[]; S=[]; full=[]
        for e,_,W in r.iter_events():
            c=np.cumsum(np.pad(W.astype(np.float64),((0,0),(1,0))),axis=1); rs=c[:,3:]-c[:,:-3]
            S.append((e,W.max(1),W.argmax(1),rs.max(1),W.min(1)))
            if len(full)<300 and not r.blocked[e].any(): full.append(rs)
        nr=np.maximum(1.4826*np.median(np.abs(np.concatenate(full,1)),1),1e-3) if len(full)>20 else nz*np.sqrt(3)*1.3
        for e,amp,t,rs,mn in S:
            sig=np.maximum(amp/nz,rs/nr); good=~r.ref.never&~((mn<-NSIG*nz)&(-mn>.5*amp)); ok=(sig>=NSIG)&good; h=ok[o]; nb=np.zeros(512,bool)
            nb[o]=np.r_[False,h[:-1]]|np.r_[h[1:],False]; ok|=nb&good&(sig>=NSIG_NB); ch=np.flatnonzero(ok)
            if len(ch): out.append(pd.DataFrame(dict(eventId=e,feu=feu,channel=ch,amplitude=amp[ch],significance=sig[ch],max_sample=t[ch])))
        blocked[feu]=r.blocked
    return pd.concat(out,ignore_index=True)
def short_runs(b,pos,n=GAP_BRIDGE):
    """channels of the blocked runs (in position order) of at most n strips"""
    o=np.argsort(pos); o=o[np.isfinite(pos[o])]; f=np.flatnonzero(b[o])
    if not len(f): return []
    return [int(c) for g in np.split(f,np.flatnonzero(np.diff(f)>1)+1) if len(g)<=n for c in o[g]]
def settings():
    return dict(nsig=NSIG,nsig_neighbour=NSIG_NB,ratio=RATIO,floor=FLOOR,low=LOW,bridge=GAP_BRIDGE,n_ref=N_REF,nmin=NMIN,nfull=NFULL,support=SUPPORT,group=GRP,templates=NTMPL,group_min=NGRP,ac=AC,ac_f=AC_F,ac_floor=AC_FLOOR)
def install_beam(wb,cfg,sidecar=None):
    """live_cm in the beam driver: hits, seeds and windows of every event know its blocked channels.
    sidecar: npz file with the working channels of EVERY trigger, for efficiencies (keys <tag>_<x|y>_event_id and _working =
    np.packbits of a 512 bool row)"""
    from wft import io as wio, seed as wseed
    from wft import reco as wreco
    score0=wreco._candidate_score
    def score(P,plane,fit):
        ok,d=score0(P,plane,fit)
        return ok and supported(P,fit),d
    if SUPPORT: wreco._candidate_score=score           # an unsupported fit is 'implausible': another cluster wins, the track is not gated
    install(); st=dict(blocked={}); side={}; win0=wb._windows_for_tag; seed0=wb.seeds_from_hits_beam
    def read(path,feus):
        import re
        tag=re.search(r'_datrun_(.+)_feu-combined',path).group(1); st['blocked']={}; h=hits(cfg,tag,feus,st['blocked'])
        if sidecar:
            for p,f in zip('xy',feus):
                b=st['blocked'].get(f,{}); ev=np.array(sorted(b),np.int64); side[f'{tag}_{p}_event_id']=ev; side[f'{tag}_{p}_working']=np.packbits(~np.array([b[e] for e in ev]).reshape(len(ev),-1),axis=1)
            np.savez_compressed(sidecar,**side)
        return h
    def seeds(df,pos_maps,feu_x,feu_y,dead=None,**k):
        out={}; fe={'x':feu_x,'y':feu_y}; plain=[]
        for e,g in df.groupby('eventId',sort=False):
            d={}; n=0
            for p,f in fe.items():
                b=st['blocked'][f].get(e); n+=0 if b is None else int(b.sum())
                d[p]=sorted(set((dead or {}).get(p,[]))|set(short_runs(b,pos_maps[f]) if b is not None and b.any() else []))
            if n==0: plain.append(e); continue
            out.update(seed0(g,pos_maps,feu_x,feu_y,dead=d,**k))
        out.update(seed0(df[df.eventId.isin(plain)],pos_maps,feu_x,feu_y,dead=dead,**k)); return out
    def windows(cfg_,tag,pos_maps,seeds_,wanted,pad,dead=None):
        pay=win0(cfg_,tag,pos_maps,seeds_,wanted,pad,dead=dead)
        for eid,w,*_ in pay:
            for p,f in (('x',cfg_.MX17_FEU_X),('y',cfg_.MX17_FEU_Y)):
                b=st['blocked'].get(f,{}).get(eid)
                if b is None or not b.any(): continue
                for P in w.get(p) or []:
                    m=b[np.asarray(P['ch'],int)]
                    if m.any(): P['missing']=np.repeat(m[:,None],P['W'].shape[1],1)
                R=w.get(f'_rescue_{p}')
                if R is not None: R['noise']=np.where(b,1e9,R['noise'])
        return pay
    wb.read_hits_tag=read; wb.seeds_from_hits_beam=seeds; wb._windows_for_tag=windows
