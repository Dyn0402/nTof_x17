"""disp.py N.. -- before / after: waveforms of D triggers.  Rows: x and y view; columns: pass 2 (file pedestal, plain median) and live_cm; channels in position order"""
import numpy as np,pandas as pd,matplotlib.pyplot as plt,sys,s1,live_cm
from wft import io as wio
cfg=s1.cfgof('run_145','stat090_0000'); pm=wio.strip_position_map(cfg)
def show(tag,ev,title,out,tracks=None):
    n=len(ev); fig,ax=plt.subplots(4,n,figsize=(3.2*n,12),sharex=True,layout='constrained'); init,it=wio.FeuReader.__init__,wio.FeuReader.iter_events; W={}
    for m in (0,1):
        if m: live_cm.install()
        for f in (1,2):
            r=wio.FeuReader([x for x in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,f) if wio.file_tag(x)==tag][0])
            for e,_,w in r.iter_events(set(ev)): W[m,f,e]=(w,r.blocked[e] if m else None)
    wio.FeuReader.__init__,wio.FeuReader.iter_events=init,it
    for j,e in enumerate(ev):
        for i,(f,m) in enumerate(((1,0),(1,1),(2,0),(2,1))):
            o=np.argsort(pm[f]); o=o[np.isfinite(pm[f][o])]; w,b=W[m,f,e]; Z=w[o].copy(); a=ax[i,j]
            if b is not None: Z[b[o]]=np.nan
            cm=plt.get_cmap('RdBu_r').copy(); cm.set_bad('0.8'); h=a.imshow(Z,aspect='auto',origin='lower',vmin=-200,vmax=200,cmap=cm,extent=(0,1.2,pm[f][o[0]],pm[f][o[-1]]),interpolation='nearest')
            if tracks is not None:
                for q in tracks[(tracks.event_id==e)&(tracks['mode']==('live' if m else 'pass2'))].itertuples():
                    v='x' if f==1 else 'y'; p0,tn=getattr(q,v+'_p0'),getattr(q,v+'_tan_theta',None); 
                    t0=getattr(q,v+'_t0')/1000; a.plot([t0,t0+.9],[p0,p0+28*tn],color='k',lw=1,ls='--'); a.set_xlim(0,1.2)
            if j==0: a.set_ylabel(f"{'x' if f==1 else 'y'} [mm]   {'live_cm' if m else 'pass 2'}")
            if i==0: a.set_title(title[j],fontsize=9)
            if i==3: a.set_xlabel('time in window [us]')
    fig.colorbar(h,ax=ax,label='ADC (grey: blocked channel; dashed: fitted track, from the mesh over 28 mm of drift)',shrink=.5); fig.savefig(out,dpi=80); plt.close(fig)
if __name__=='__main__' and 'wrong' in sys.argv:
    T=pd.read_parquet('ev_tracks.parquet').reset_index(drop=True); T=T[(T.run=='run_145')&(T.tag=='260805_14H06_002')]; ms=T.drop_duplicates('event_id').set_index('event_id').ms; q=[18718,23487,21039]; show('260805_14H06_002',q,[f'{e}, {ms[e]:.1f} ms' for e in q],'fig_wrong.png',T); sys.exit()
if __name__=='__main__':
    T=pd.read_parquet('ev_tracks.parquet'); T=T[T.subrun=='stat090_0000']; T=T[T.run=='run_145']; tag='260805_14H06_002'; T=T[T.tag==tag]; T=T.drop_duplicates(['mode','event_id','track_id']); rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
    P=T[T['mode']=='pass2']; L=T[T['mode']=='live']; sP,sL=set(P.event_id),set(L.event_id); ms=T.drop_duplicates('event_id').set_index('event_id').ms
    def pick(q,n=5): q=sorted(q); return [int(v) for v in rng.choice(q,min(n,len(q)),replace=False)]
    junk=pick(set(P[(P.ms.between(8,20))&~P.wall].event_id)-sL); gain=pick(set(L[(L.ms.between(18,27))&L.wall&(L.dca<40)].event_id)-set(P[P.dca<40].event_id)); late=pick(set(L[(L.ms>30)&L.wall].event_id)&sP)
    for n,q in (('false_removed',junk),('gained',gain),('late',late)):
        if q: show(tag,q,[f'{e}, {ms[e]:.1f} ms' for e in q],f'fig_display_{n}.png',T); print(n,q)
