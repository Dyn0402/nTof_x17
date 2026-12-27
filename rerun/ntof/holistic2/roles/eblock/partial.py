"""partial.py DIR RUN SUB TAG ARM -- do channels with partial pick-up give signal?  Hits (cluster strips, corrected waveform peak above 100 ADC and 6 sigma) per channel, own-wall triggers, by state class r = w/(a med),
early (1-4 ms) against the same channels late; class from the noise of the same channel in the PREVIOUS and NEXT trigger of the pulse, because a signal raises w itself."""
import sys,glob,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/eblock/code')
from wft import io as wio
from rerun.ntof.ringing import live_cm as L
from donors import FE
L.AC=True; D,run,sub,tag,arm=sys.argv[1:6]
t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_{run}_{sub}.parquet',columns=['tag','event_id','bunch','intensity_e10','has_beam','in_bunch','t_since_flash_ns','is_flash','wall_'+arm]); t=t[(t.tag==tag)&t.has_beam&t.in_bunch&~t.is_flash].drop_duplicates('event_id').set_index('event_id'); t['ms']=t.t_since_flash_ns/1e6
O=[]
for p,feu in zip('xy',FE[arm]):
    r=wio.FeuReader(glob.glob(f'{D}/*_{tag}_{feu:02d}.root')[0]); a=r.tree.arrays(['amplitude'],entry_stop=1500,library='np')['amplitude']; R=L.Ref(np.stack([x.reshape(-1,512) for x in a if len(x)==r.n_sample*512]).astype(np.float32)); lv=~R.never; prev=None; buf=[]
    L.AC_F,L.AC_FLOOR=0,0                          # everything is kept, the class is made here
    want=set(t.index[(t.ms<4.5)|((t.ms>35)&(t.ms<45))])
    for e,_,W,raw in r.iter_events(want,with_raw=True):
        X=raw.T; w=L.dnoise(X.astype(np.float32)); al=np.clip(np.percentile(w[lv]/R.wmed[lv],95),0,1); q=t.loc[e]; buf.append((e,q.bunch,q.ms,q.intensity_e10>=600,bool(q['wall_'+arm]),w,al,X))
    for i in range(1,len(buf)-1):
        e,b,ms,ded,wall,w,al,X=buf[i]
        if buf[i-1][1]!=b or buf[i+1][1]!=b or ms<1: continue
        if ms>30 and i%2: continue
        # state from the neighbours in time
        rr=np.sqrt((buf[i-1][5]/buf[i-1][6])*(buf[i+1][5]/buf[i+1][6]))/R.wmed; dead=np.maximum(buf[i-1][5],buf[i+1][5])<3.2
        bad=w<np.maximum(.25*al*R.wmed,3.2)
        x=X.astype(np.float32)-R.ped; out=np.zeros_like(x)
        for k in range(8):
            sl=slice(64*k,64*k+64); g=~bad[sl]&lv[sl]
            if g.sum()<8: continue
            c=np.median(x[:,sl][:,g],1); y=x[:,sl]-c[:,None]*R.beta[sl]; cc=(c*c).sum(); d=c@y/max(cc,1); ys=y-np.outer(c,d); f=(ys.max(0)/R.noise[sl]>5)
            for ch in np.flatnonzero(f): n=np.flatnonzero(~f&(np.abs(np.arange(64)-ch)<=4)); d[ch]=np.median(d[n]) if len(n)>=2 else 0
            out[:,sl]=y-np.outer(c,d)
        z=out.max(0); hit=(z>100)&(z>6*R.noise)&(out.min(0)>-.4*z)&lv; hit&=np.r_[False,hit[:-1]]|np.r_[hit[1:],False]
        for nm,m in (('dead',dead),('0-.25',(rr<.25)&~dead),('.25-.4',(rr>=.25)&(rr<.4)&~dead),('.4-.55',(rr>=.4)&(rr<.55)&~dead),('.55-.7',(rr>=.55)&(rr<.7)&~dead),('.7-.9',(rr>=.7)&(rr<.9)&~dead),('>.9',(rr>=.9)&~dead)):
            O.append((arm,p,min(int(ms*2)/2,30),ded,wall,nm,int((m&lv).sum()),int((hit&m).sum())))
    L.AC_F,L.AC_FLOOR=.25,3.2
T=pd.DataFrame(O,columns=['arm','p','ms','ded','wall','cls','n','hits']); T=T.groupby(['arm','p','ms','ded','wall','cls']).sum().reset_index(); T['tag']=tag; T.to_parquet(f'partial_{run}_{tag}_{arm}.parquet')
