"""thru9.py -- calo's Geant4 12B born in wall scintillator (swl), plastic (spl), liquid (sls): events with a charged track in two opposite chambers (A-C, B-D) and at least one arm triggering (wall > 0.3 MeV, plastic > 2.8 MeV): how often do both plastics fire (> 0.65 MeV)?"""
import pandas as pd,numpy as np,glob
for k in ('swl','spl','sls','b12m'):
    n=0; R=[]
    for f in glob.glob(f'../calo/sim/{k}_*.parquet'): z=pd.read_parquet(f); n+=z.nsim.iloc[0]; R.append(z.assign(event=z.event.astype(str)+f[-10:]))
    d=pd.concat(R); d['w']=d[['g0','g1','g2','g3']].max(axis=1); d['p']=d[['pL','pR']].max(axis=1); d['trg']=(d.w>.3)&(d.p>2.8); q=d.pivot_table(index='event',columns='arm',values=['w','p','trg','ntrk'],fill_value=0); out=[]; one=0
    for a,b in ((0,2),(1,3)):
        m=(q['ntrk'][a]>=1)&(q['ntrk'][b]>=1)&((q['trg'][a]>0)|(q['trg'][b]>0))
        for x,y in ((a,b),(b,a)): g=q[m&(q['trg'][x]>0)]; out.append(g['p'][y].to_numpy())
    single=(d.trg&(d.ntrk>=1)).sum(); o=np.concatenate(out); print(k,'born',n,'triggers with own track',single,'opposite-arm crossers',len(o),'ratio %.4f'%(len(o)/max(single,1)),'other plastic > 0.65 MeV: %.2f'%((o>.65).mean() if len(o) else np.nan),'all triggers',int(d.trg.sum()))
