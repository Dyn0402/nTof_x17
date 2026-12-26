s=open('live_cm.py').read()
s=s.replace("""        W=X-s.beta*np.repeat(c,CNS,1); W[:,blocked]=0
        return W,blocked""","""        W=X-s.beta*np.repeat(c,CNS,1)
        if blocked.any(): blocked|=~bad&(np.median(W,0)<-LOW*s.noise)      # just released, baseline still low: censored as well
        W[:,blocked]=0
        return W,blocked""").replace("RATIO, FLOOR = 64, 8, 1500, 0.2, 3.5","RATIO, FLOOR, LOW = 64, 8, 1500, 0.2, 3.5, 3.0")
s+='''
# ---- seeding and fit windows of ntof_tracking.wft_beam -------------------------------------------------------------
NSIG, GAP_BRIDGE = 5.0, 4            # hit threshold; blocked runs of at most GAP_BRIDGE strips are bridged like dead strips
STATS={}
def hits(cfg,tag,feus,blocked):
    """the analyser's hit table, made from the corrected waveforms (peak or 3-sample sum above 5 sigma of the working noise)"""
    import pandas as pd
    from wft import io as wio
    out=[]
    for feu in feus:
        f=[f for f in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,feu) if wio.file_tag(f)==tag]
        if not f: continue
        r=wio.FeuReader(f[0]); nz=r.noise.astype(float); ev=[]; S=[]; full=[]
        for e,_,W in r.iter_events():
            c=np.cumsum(np.pad(W.astype(np.float64),((0,0),(1,0))),axis=1); rs=c[:,3:]-c[:,:-3]
            S.append((e,W.max(1),W.argmax(1),rs.max(1),W.min(1)))
            if len(full)<300 and not r.blocked[e].any(): full.append(rs)
        nr=np.maximum(1.4826*np.median(np.abs(np.concatenate(full,1)),1),1e-3) if len(full)>20 else nz*np.sqrt(3)*1.3
        for e,amp,t,rs,mn in S:
            sig=np.maximum(amp/nz,rs/nr); ok=(sig>=NSIG)&~r.ref.never&~((mn<-NSIG*nz)&(-mn>.5*amp)); ch=np.flatnonzero(ok)
            if len(ch): out.append(pd.DataFrame(dict(eventId=e,feu=feu,channel=ch,amplitude=amp[ch],significance=sig[ch],max_sample=t[ch])))
        blocked[feu]=r.blocked
    return pd.concat(out,ignore_index=True)
def short_runs(b,pos,n=GAP_BRIDGE):
    """channels of the blocked runs (in position order) of at most n strips"""
    o=np.argsort(pos); o=o[np.isfinite(pos[o])]; f=np.flatnonzero(b[o]); 
    if not len(f): return []
    return [int(c) for g in np.split(f,np.flatnonzero(np.diff(f)>1)+1) if len(g)<=n for c in o[g]]
def install_beam(wb,cfg):
    """live_cm in the beam driver: hits, seeds and windows of every event know its blocked channels"""
    from wft import io as wio, seed as wseed
    install(); st=dict(blocked={}); win0=wb._windows_for_tag; seed0=wb.seeds_from_hits_beam
    def read(path,feus):
        import re
        tag=re.search(r'_datrun_(.+)_feu-combined',path).group(1); st['blocked']={}; return hits(cfg,tag,feus,st['blocked'])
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
'''
open('live_cm.py','w').write(s)
