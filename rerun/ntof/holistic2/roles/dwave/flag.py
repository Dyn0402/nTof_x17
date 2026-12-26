"""flag.py -- flag for the EXISTING pass-2 D tables, without a new reconstruction: a track is confirmed when, after live_cm, at least 2 channels (3.5 sigma, one of them 5)
lie in its fitted column in BOTH views.  Cut chosen on even, quoted on odd acquisitions.  Uses scan_v2/."""
import numpy as np,pandas as pd,glob,s1
from wft import io as wio
pm=wio.strip_position_map(s1.cfgof('run_145','stat090_0000')); out=[]
D=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',columns=['run','tag','ev','ms','gated','dca_source_mm','wall_D','coinc_D','x_local','y_local','track_id','x_rank','y_rank'],filters=[('gated','==',True)])
from ev import p2dir
for f in sorted(glob.glob('scan_v2/scan_*_x.npz')):
    q=f[:-4].split('/')[1].split('_'); run,sub,tag='_'.join(q[1:3]),'_'.join(q[3:5]),'_'.join(q[5:8]); d=D[D.tag==tag].copy(); C=pd.read_parquet(p2dir(run,sub)/f'{run}_{sub}_{tag}_D.candidates.parquet').drop_duplicates(['event_id','plane','rank']).set_index(['event_id','plane','rank'])
    for p,feu in (('x',1),('y',2)):
        z=np.load(f.replace('_x.npz',f'_{p}.npz')); ix={int(e):i for i,e in enumerate(z['ev'])}; pk,mn=z['pk'],z['mn']; n3=[];n5=[];wk=[]; bl=z['blocked']
        for e,r in zip(d.ev,d[p+'_rank']):
            try: c=C.loc[(e,p,r)]
            except KeyError: n3.append(-1);n5.append(-1);wk.append(np.nan);continue
            w=np.abs(pm[feu]-(c.p0+14*c.tan_theta))<=14*abs(c.tan_theta)+2; Z=pk[ix[e]][w].astype(float); g=mn[ix[e]][w]>-5; n3.append(int(((Z>3.5)&g).sum())); n5.append(int(((Z>5)&g).sum())); wk.append(1-np.unpackbits(bl[ix[e]])[w].mean())
        d['n3'+p],d['n5'+p],d['wk'+p]=n3,n5,wk
    out.append(d)
d=pd.concat(out); d['odd']=d.tag.str[-3:].astype(int)%2==1; d.to_parquet('flag_tracks.parquet'); print(len(d),'tracks; rank lookup failed',(d.n3x<0).mean().round(3))
rules={'none':np.ones(len(d),bool),'>=1 ch 5s both':(d.n5x>=1)&(d.n5y>=1),'>=2 ch, one 5s, both':(d.n5x>=1)&(d.n5y>=1)&(d.n3x>=2)&(d.n3y>=2),'>=2 ch 5s both':(d.n5x>=2)&(d.n5y>=2),'>=3 ch, one 5s, both':(d.n5x>=1)&(d.n5y>=1)&(d.n3x>=3)&(d.n3y>=3)}
for odd in (False,True):
    print('ODD' if odd else 'EVEN')
    for n,m in rules.items():
        g=d[m&(d.odd==odd)]; a=d[d.odd==odd]; s=[]
        for lo,hi in ((8,20),(20,24),(24,30),(30,76)):
            k=g[g.ms.between(lo,hi)]; k0=a[a.ms.between(lo,hi)]; w=(k0.wall_D&(k0.dca_source_mm<40)).sum(); s.append(f'{lo}-{hi}: kept {len(k)/len(k0):.3f}, no wall {1-k.wall_D.mean():.2f}, wall+pointing kept {(k.wall_D&(k.dca_source_mm<40)).sum()/w:.3f} ({w})')
        print(f'{n:22s}',' | '.join(s))
