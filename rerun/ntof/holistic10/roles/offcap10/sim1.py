"""sim1.py -- tracked own-arm triggers per 7e12 protons from single captures at the ROOM1231 capture points (gamma10's photon-gun runs and my own), by region, on/off capsule, arm, time.  Same track rule as the hall runs (>= 20 mm in the gap, |tan| < .5), px = u - 239.6 tu relative to the capsule tracks"""
import sys,os,glob,numpy as np,pandas as pd,uproot; G1='/media/ucla/work/ntof_pass2/holistic10/gamma10/'; sys.path.insert(0,G1); import ana; from ntof_calorimetry import scint_cal as sc
REGN=None
def load(dirs,halo,src_kinds='GSOMEN',nr=20,seeds=None):
    O=[]; N={}
    for R in dirs:
        for f in sorted(glob.glob(R+'b_3he_?_*_clu.root')):
            s=f.split('_')[-3]; sd=int(f.split('_')[-2])
            if (seeds and not seeds[0]<=sd<=seeds[1]) or s not in src_kinds or (sd>=50)!=halo or 'Run Summary' not in open(f.replace('_clu.root','.log')).read(): continue
            x=uproot.open(f)['clu'].arrays(['ev','p','g','arm','ntr','tu','tv','u','v','ke','ytr','dca','t','x','y','z','vol','Z'],library='np'); q=dict(np.load(f'{R}src_3he_{s}_{sd}.npz')); w=q['w']*(ana.rw('3he')[q['pt']] if sd<3 else 1.); N[f]=len(w); m=np.flatnonzero(x['ntr']>0); e=x['ev'][m]
            d=pd.DataFrame({k:x[k][m] for k in('arm','ntr','tu','tv','u','v','ke','ytr','dca','x','y','z','vol','Z')}); d['w']=w[e]; d['t']=q['t'][e]/1e6; d['reg']=q['reg'][e]; d['pt']=q['pt'][e]; d['Zs']=q['Z'][e]; d['s']=s; d['f']=len(N); d['trig']=0.
            r=np.random.default_rng(1)
            for i,A in enumerate('DBAC'):
                k=np.flatnonzero(d.arm==i); P,Gm=x['p'][m][k].astype(float),x['g'][m][k].astype(float); d.loc[d.index[k],'trig']=np.mean([np.asarray(sc.triggers(P,Gm,A,r,period='prod')[0]) for _ in range(nr)],0) if len(k) else 0
            d['pm']=x['p'][m].max(1); O.append(d)
    d=pd.concat(O,ignore_index=True); n=len(N); d['w']/=n; return d,n
if __name__=='__main__':
    import src; d,n=load([ana.R],False); print('runs',n,'tracks',len(d),'triggered',d.trig.sum()); d['px']=d.u-239.6*d.tu
    c=(d.reg==0)&(d.dca<20); med=d[c].groupby('arm').px.median(); print(src.REG,med.to_dict()); d['px']-=d.arm.map(med); d['off']=d.px.abs()>40; k=d[d.t.between(3,16)]; k=k.assign(wt=k.w*k.trig)
    g=k.groupby(['reg','off','arm']).agg(w=('wt','sum'),e=('wt',lambda v:(v**2).sum()**.5),n=('trig','sum')).unstack('arm'); print(g.round(3).to_string()); g=k.groupby(['off','arm']).agg(w=('wt','sum'),e=('wt',lambda v:(v**2).sum()**.5),n=('trig','sum')); print(g.round(3).to_string())
