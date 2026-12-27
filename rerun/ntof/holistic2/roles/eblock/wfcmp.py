"""wfcmp.py DIR RUN SUB TAG ARM -- waveform treatments compared per trigger before 16 ms: pass 2 (gated deflect), live_cm, live_cm + deflect (event coupling refitted on the working channels).
Per trigger and view: channels below -5 sigma, channels above +5, clusters of >= 3 strips; and the charge kept by a real late track added to the raw samples (working channels only)."""
import sys,glob,numpy as np,pandas as pd
from wft import io as wio
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/eblock/code')
from rerun.ntof.ringing import live_cm as L, deflect as DF
assert hasattr(L,'AC'),L.__file__
from donors import posmap,FE,late
Init0=wio.FeuReader.__init__
if __name__=='__main__':
    D,run,sub,tag,arm=sys.argv[1:6]; pm=posmap(arm); rng=np.random.default_rng(2)
    t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_{run}_{sub}.parquet',columns=['tag','event_id','intensity_e10','has_beam','in_bunch','t_since_flash_ns','is_flash','wall_'+arm,'coinc_'+arm]); t=t[(t.tag==tag)&t.has_beam&t.in_bunch&~t.is_flash].set_index('event_id'); t['ms']=t.t_since_flash_ns/1e6
    h=t[((t.ms>1)&(t.ms<16))|((t.ms>40)&(t.ms<50))]; h=pd.concat([g.sample(min(len(g),60),random_state=1) for _,g in h.groupby([np.digitize(h.ms,[2,3,4,5,6,8,10,12,16]),h.intensity_e10>=600,h['wall_'+arm].fillna(False)])]); don=late(run,sub,arm); don=don[don.tag==tag]
    O=[]
    def ac(q,x):
        L.AC=True
        try: return q.correct(x)
        finally: L.AC=False
    for p,feu in zip('xy',FE[arm]):
        f=glob.glob(f'{D}/*_{tag}_{feu:02d}.root')[0]; r=wio.FeuReader(f); a=r.tree.arrays(['amplitude'],entry_stop=1500,library='np')['amplitude']; a=np.stack([x.reshape(-1,512) for x in a if len(x)==r.n_sample*512]).astype(np.float32); L.AC=False; ref=L.Ref(a); L.AC=True; rac=L.Ref(a); print(p,'nfull',ref.nfull,rac.nfull,'templates',len(ref.tmpl),len(rac.tmpl),'noise',np.median(ref.noise).round(1),np.median(rac.noise).round(1),'pass2',np.median(r.noise).round(1))
        order=np.argsort(pm[p]); nzp=np.maximum(r.noise,1)
        def p2(raw):
            x=raw.astype(np.float32)-r.ped; w=DF.plain_cm(x); return (DF.deflect(x,r.noise) if DF.ringing(w,r.noise)>=3 else w),None
        dw={}
        for e,_,W,raw in r.iter_events(set(don.event_id.sample(min(150,len(don)),random_state=1)),with_raw=True):
            g=don[don.event_id==e]
            if len(g)!=1: continue
            g=g.iloc[0]; w,_=ac(rac,raw.T); c0=g[p+'_p0']; c1=c0+28*g[p+'_tan_theta']; s=(pm[p]>=min(c0,c1)-2)&(pm[p]<=max(c0,c1)+2); S=np.where(s[None]&(w>2*rac.noise),w,0); 
            if S.sum()>800: dw[e]=S
        dk=list(dw)
        for e,_,W,raw in r.iter_events(set(h.index),with_raw=True):
            raw=raw.T; q=h.loc[e]; k=dw[dk[rng.integers(len(dk))]]; mx=raw+np.round(k); mx=np.clip(mx,0,4095)
            o=dict(ev=e,p=p,ms=q.ms,ded=q.intensity_e10>=600,wall=bool(q['wall_'+arm]),coinc=bool(q['coinc_'+arm])); bl=ref.correct(raw)[1]; b0=ac(rac,raw)[1]; o['blocked']=b0.mean(); o['blocked_live']=bl.mean(); on=(k.max(0)>0); o['don_work']=(k*~b0).sum()/k.sum()
            for n,fn,nz in (('p2',p2,nzp),('live',ref.correct,ref.noise),('lcd',lambda x:ac(rac,x),rac.noise)):
                w,_=fn(raw); z=w/nz; o[n+'_neg']=int((z.min(0)<-5).sum()); hit=(z.max(0)>5); o[n+'_hit']=int(hit.sum()); i=np.flatnonzero(hit[order]); gs=np.split(i,np.flatnonzero(np.diff(i)>2)+1) if len(i) else []; o[n+'_clu']=sum(len(x)>=3 for x in gs)
                w2,_=fn(np.where(b0[None],raw,mx)); kb=k*~b0; m=kb>0; o[n+'_keep']=float((w2-w)[m].sum()/kb.sum()) if kb.sum()>600 else np.nan
            O.append(o)
    T=pd.DataFrame(O); T.to_parquet(f'wfcmp_{run}_{tag}_{arm}.parquet'); T['bin']=pd.cut(T.ms,[1,2,3,4,6,8,12,16,60]); 
    pd.set_option('display.width',250); print(arm,run); print(T.groupby(['p','ded','bin'],observed=True).agg(n=('ev','size'),blocked=('blocked','mean'),blocked_live=('blocked_live','mean'),**{f'{n}_{c}':(f'{n}_{c}','mean' if c!='keep' else 'median') for c in ('neg','hit','clu','keep') for n in ('p2','live','lcd')}).round(2).to_string()); print(T[~T.wall].groupby(['p','ded','bin'],observed=True)[['p2_clu','live_clu','lcd_clu']].mean().round(2).unstack(0).to_string())
