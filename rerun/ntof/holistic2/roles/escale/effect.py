"""effect.py -- what the new calibration changes: triggers per arm of the capture and 12B samples of `calo` (sim/<tag>_*.parquet) and the share of triggers with two electron tracks in the gap, with (1) scint's edges in MeV and a 12 % MIP resolution, (2) scint_cal, (3) the 'gamma step' edges 2.0-2.6 MeV of `early`, (4) old mV edges with 50 mV/MeV for B. -> effect.csv"""
import pandas as pd,numpy as np,glob,re,scint_cal as S; H='/media/ucla/work/ntof_pass2/holistic/calo/sim/'; A='ABCD'; SA={0:3,1:1,2:0,3:2}; R=[]
EP=S.ED.scint; tags=sorted({re.sub(r'_\d+\.parquet$','',f.split('/')[-1]) for f in glob.glob(H+'*.parquet')})
for t in tags:
    fs=sorted(glob.glob(H+t+'_[0-9]*.parquet'))[:60]
    try: d=pd.concat([pd.read_parquet(f,columns=['arm','g0','g1','g2','g3','pL','pR','ntrk']) for f in fs])
    except Exception as e: print(t,'skipped',str(e)[:60]); continue
    for g,x in d.groupby('arm'):
        a=A[SA[g]]; rng=np.random.default_rng(1); p=x[['pL','pR']].to_numpy(float); w=x[['g0','g1','g2','g3']].to_numpy(float); q=np.clip(p+rng.normal(size=p.shape)*.12*np.sqrt(p*3.4),0,None); wq=np.clip(w+rng.normal(size=w.shape)*.1*np.sqrt(w*.47),0,None); we=np.array([EP[f'W{a}{i}'] for i in(1,2,3,4)]); W=(wq>we).any(1)
        T=dict(scint=(q>[EP[a+'1'],EP[a+'2']]).any(1)&W,new=S.triggers(p,w,a,np.random.default_rng(2))[0],gamma=(q>[2.6,2.6] if a in'A' else q>[2.0,2.2]).any(1)&W)
        for k,o in T.items(): R.append(dict(sample=t,arm=a,edges=k,n=int(o.sum()),pair=float((x.ntrk.to_numpy()[o]>=2).mean()),npair=int((x.ntrk.to_numpy()[o]>=2).sum())))
R=pd.DataFrame(R); R.to_csv('effect.csv',index=False)
for t,x in R.groupby('sample'):
    n=x.pivot(index='arm',columns='edges',values='n'); f=x.pivot(index='arm',columns='edges',values='pair')*1e5; print(t); print(pd.concat([n.new,(n.new/n.scint).rename('new/scint'),(n.gamma/n.scint).rename('gamma/scint'),f.scint.rename('pairs/1e5 scint'),f.new.rename('pairs/1e5 new'),(f.new/f.scint).rename('ratio')],axis=1).round(3).to_string())
