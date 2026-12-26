"""b1.py -- are the lost D tracks on blocked channels?  Observed share of D-own wall+plastic triggers with a cluster in both views against
the share expected from late donor tracks laid over the same triggers' blocked-channel masks (strip level)."""
import numpy as np,pandas as pd,glob,json,sys
from wft import io as wio
from ntof_tracking import wft_beam as wb
S1='/media/dylan/data/x17/sept26_prelim/stage1/candidates_{}_{}.parquet'
ARM=sys.argv[1]; b=json.load(open(f'/media/ucla/work/ntof_pass1/bundles/pf/{ARM}_E2_beam/bundle.json'))
cfg=wb.BeamConfig(KEY='k',RUN='run_145',SUB_RUN='stat090_0000',DET_NAME=f'mx17_{ARM}',MX17_FEU_X={'A':3,'C':7}[ARM],MX17_FEU_Y={'A':4,'C':8}[ARM],BASE_PATH='/media/ucla/work/ntof_pass1/runs/',OUT_BASE='/tmp')
pm=wio.strip_position_map(cfg); POS={'x':pm[cfg.MX17_FEU_X],'y':pm[cfg.MX17_FEU_Y]}; dead={p:np.isin(np.arange(512),b['dead'][p]) for p in 'xy'}
def clusters(fire,ok,p,gap=2,nmin=3):
    """runs of firing strips in position order, up to `gap` silent working strips between; strips not ok are skipped"""
    o=np.argsort(POS[p]); o=o[np.isfinite(POS[p][o])&ok[o]]; f=np.flatnonzero(fire[o])
    if len(f)<nmin: return []
    g=np.split(f,np.flatnonzero(np.diff(f)>gap)+1); return [o[k] for k in g if len(k)>=nmin]
E=[3,5,8,10,12,14,16,18,20,22,24,26,30,40,76]
if __name__=='__main__':
    rng=np.random.default_rng(1)
    for run in ('run_145',):
        rows=[]; donors=[]; hosts=[]
        for f in sorted(glob.glob(f'scan{ARM}_{run}_*_x.npz')):
            sub='_'.join(f.split('_')[3:5]); tag='_'.join(f.split('_')[5:8]); X=np.load(f); Y=np.load(f.replace('_x.npz','_y.npz')); c=pd.read_parquet(S1.format(run,sub),columns=['eventId','coinc_'+ARM+'','is_flash']); D={'x':{k:X[k] for k in X},'y':{k:Y[k] for k in Y}}
            c=c[c['coinc_'+ARM]&(c.is_flash==0)]; iy={e:i for i,e in enumerate(D['y']['ev'])}; ix={e:i for i,e in enumerate(D['x']['ev'])}
            for e in c.eventId:
                if e not in ix or e not in iy: continue
                r=dict(e=int(e),sub=sub,run=run,ms=D['x']['ms'][ix[e]]); F={};OK={}
                for p,i in (('x',ix[e]),('y',iy[e])):
                    d=D[p]; bl=np.unpackbits(d['blocked'][i]).astype(bool); ok=~bl&~d['never']&~dead[p]; fire=(d['pk'][i]>5)&(d['mn'][i]>-5); cl=clusters(fire,ok,p); r['n'+p]=len(cl); r['live'+p]=(ok).mean(); F[p]=cl;OK[p]=ok
                    r['q'+p]=max([float(d['q'][i][k].astype(float).sum()) for k in cl],default=0.); r['s'+p]=max([len(k) for k in cl],default=0)
                rows.append(r); hosts.append(OK)
                if r['ms']>30 and r['nx']==1 and r['ny']==1: donors.append((F['x'][0],F['y'][0]))
        T=pd.DataFrame(rows); T['trk']=(T.nx>0)&(T.ny>0)
        ex=[]
        for OK in hosts:
            k=[]
            for j in rng.integers(0,len(donors),20):
                g=True
                for p,ch in zip('xy',donors[j]):
                    fire=np.zeros(512,bool); fire[ch]=True; g=g and len(clusters(fire&OK[p],OK[p],p))>0
                k.append(g)
            ex.append(np.mean(k))
        T['acc']=ex; T.to_parquet(f'acc_b1{ARM}_{run}.parquet'); late=T[T.ms>30]; f0=late.trk.mean()/late.acc.mean()
        print(run,'donors',len(donors),'late share with a track',late.trk.mean().round(3),'late acc',late.acc.mean().round(3))
        for lo,hi in zip(E[:-1],E[1:]):
            s=T[(T.ms>=lo)&(T.ms<hi)]; n=len(s)
            if n<20: continue
            o=s.trk.mean(); e=np.sqrt(o*(1-o)/n); one=s[(s.nx==1)&(s.ny==1)]
            print(f'  {lo:2d}-{hi:2d} ms n {n:5d} working x {s.livex.mean():.2f} y {s.livey.mean():.2f} | track in both views {o:.3f}+-{e:.3f} expected from the mask {s.acc.mean()*f0:.3f} | x only {(s.nx>0).mean():.2f} y only {(s.ny>0).mean():.2f} | charge median of single x {one.qx.median():.0f} y {one.qy.median():.0f} strips {one.sx.median():.0f} {one.sy.median():.0f} multi {((s.nx>1)|(s.ny>1)).mean():.2f}')
