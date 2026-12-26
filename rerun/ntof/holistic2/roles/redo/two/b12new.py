"""b12new.py -- the 12B sample of 26 December (geant/sim/prod: 41 files, birth points for the beam at (10,4.5) and (6,0) mm) reduced exactly like simred.py, with a weight per event for the beam (pipe axis) at (10.9,7.0), (10,4.5), (12,6), (6,0) mm from the capsule axis. Weights as in geant/truth2.py: density at the place / density of the mixture. -> cache/simnew_b12.parquet"""
import glob,json,os,sys,numpy as np,pandas as pd
G='/media/ucla/work/ntof_pass2/holistic2/geant/'; sys.path[:0]=[G+'b12']; import beamweight as BW
PL={'10.9_7':(10.9,7.),'10_4.5':(10.,4.5),'12_6':(12.,6.),'6_0':(6.,0.)}; F=sorted(glob.glob(G+'sim/prod/*_arms.parquet')); O=[]; NG={}; T={a:0 for a in range(4)}
for i,f in enumerate(F):
    b=f[:-13]; n=int(open(b+'_skim.csv').read().split()[1].split(',')[0]); g=(6.,0.) if os.path.basename(b).startswith('f') else (10.,4.5); NG[g]=NG.get(g,0)+n
    a=pd.read_parquet(f,columns=['event','arm','plas_max','wall_max']); t=pd.read_parquet(b+'_tracks.parquet',columns=['event','arm','particle','w_lo','w_hi','ke','gx','gy','gz','px','py','pz','tu','tv'])
    t=t[(t.w_hi-t.w_lo>=20)&t.particle.isin(['e-','e+'])&(t.tu.abs()<.5)&(t.tv.abs()<.5)].sort_values('ke',ascending=False).drop_duplicates(['event','arm']).merge(a,on=['event','arm'],how='left'); t['n2']=t.groupby('event').arm.transform('size')
    t=t[(t.n2>=2)|((t.wall_max>.2)&(t.plas_max>1.4))].merge(pd.read_parquet(b+'_events.parquet',columns=['event','x','y','z']),on='event',how='left').assign(file=i); O.append(t.drop(columns=['particle','n2']))
d=pd.concat(O,ignore_index=True); N=sum(NG.values()); D=lambda p:BW.P(d.x-BW.CAP[0]-p[0],d.z-BW.CAP[1]-p[1]); q=sum(n*D(p) for p,n in NG.items())/N
for k,p in PL.items(): d['w_'+k]=np.where(q>0,D(p)/np.where(q>0,q,1),0.)
print('files',len(F),'decays',NG,'rows',len(d),'wall missing',d.wall_max.isna().mean()); print(d[[c for c in d if c.startswith('w_') and c[2].isdigit()]].describe().round(3).to_string()); d.to_parquet('cache/simnew_b12.parquet',index=False)
