"""d1.py -- do D's 'dead' and noisy channels carry signal once the waves are gone?  Rate of peaks > 5 sigma with a firing direct neighbour, late D wall+plastic triggers"""
import numpy as np,json,s1
from wft import io as wio
from rerun.ntof.ringing.char_all import trigtime
import live_cm; live_cm.install(); cfg=s1.cfgof('run_145','stat090_0000'); pm=wio.strip_position_map(cfg); tt=trigtime('run_145','stat090_0000').t_pred_ns/1e6
for f,p in ((1,'x'),(2,'y')):
    F=[x for x in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,f)][:3]; fire=np.zeros(512);nn=0;qs=[[] for _ in range(512)]; o=np.argsort(pm[f]); o=o[np.isfinite(pm[f][o])]
    for x in F:
        r=wio.FeuReader(x); w=set(tt.index[(tt>30)].tolist())&set(r.event_ids.tolist())
        for e,_,W in r.iter_events(w):
            Z=W/r.noise[:,None]; h=(Z.max(1)>5)&(Z.min(1)>-5)&~r.blocked[e]&~r.ref.never; h=h[o]; two=h&(np.r_[False,h[:-1]]|np.r_[h[1:],False]|np.r_[False,False,h[:-2]]|np.r_[h[2:],False,False]); nn+=1; fire[o[two]]+=1
            for c in o[two]: qs[c].append(W[c].max())
    rt=np.zeros(512); rt[o]=fire[o]/nn; G=np.zeros(512,bool); G[r.ref.G]=True; dead=np.isin(np.arange(512),s1.cal.dead[p]); hot=np.isin(np.arange(512),s1.cal.hot[p]); med=np.array([np.median(q) if len(q)>4 else np.nan for q in qs])
    # expected rate = median rate of the 40 nearest ordinary channels in position
    ordn=~G&~dead&~hot&~r.ref.never; ex=np.array([np.median(rt[np.flatnonzero(ordn)[np.argsort(np.abs(pm[f][ordn]-pm[f][c]))[:12]]]) if np.isfinite(pm[f][c]) else np.nan for c in range(512)])
    for n,m in (('ordinary',ordn),('noisy group, not masked',G&~dead&~hot),('noisy group, dead',G&dead),('noisy group, hot',G&hot),('dead, not noisy',dead&~G&~r.ref.never),('hot, not noisy',hot&~G),('never',r.ref.never)):
        print(p,n,m.sum(),'rate / neighbours: 10/50/90 %',np.nanpercentile(rt[m]/ex[m],[10,50,90]).round(2) if m.any() else '','peak median',np.nanmedian(med[m]).round(0) if m.any() else '','noise',np.median(r.noise[m]).round(0) if m.any() else '','n>0.5:',(rt[m]/ex[m]>.5).sum())
    np.savez(f'd1_{p}.npz',rt=rt,ex=ex,G=G,dead=dead,hot=hot,med=med)
