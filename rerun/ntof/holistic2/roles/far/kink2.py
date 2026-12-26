"""kink2.py -- kink of crossers in both views against the exit plastic energy (quantiles): data and Geant4 (wall+plastic born, truth + muon resolution)"""
import glob,numpy as np,pandas as pd
rob=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2*1e3
J=pd.read_parquet('cache/cross.parquet'); J=J[J.cross&(J.sl.abs()>40)]; F=sorted(glob.glob('../../holistic/acscat/sim/[wp][al]?.parquet')); q=pd.concat([pd.read_parquet(f).assign(file=f) for f in F]); q=q[(q.w_max-q.w_min)>=20]; q['trig']=(q.wall_bar_eV>.31e6)&(q.plas_bar_eV>2.8e6); q=q.sort_values('ke0',ascending=False).drop_duplicates(['file','event','arm']); j=q[q.arm==2].merge(q[q.arm==3],on=['file','event'],suffixes=('A','C')); j['ent']=np.where(j.vtx_zA>0,'A','C'); tx=(j.gx0A-j.gx0C)/(j.gz0A-j.gz0C); ty=(j.gy0A-j.gy0C)/(j.gz0A-j.gz0C); g=np.random.default_rng(3); j['sl']=j.gx0A+tx*(-5.7-j.gz0A)+12.2
R=[]
for a,o,sg in (('A','C',1),('C','A',-1)):
    d=J[(J['T']*sg>.6)&J['own'+a]]; z=j[(j.ent==o)&j['trig'+a]&(j['wall_bar_eV'+o]>.15e6)&(j.sl.abs()>40)]; w=z['wt'+a]; z=z.sample(20000,replace=True,weights=w,random_state=1); r=(.0195,.0206) if a=='A' else (.0245,.0263)
    kx=(z['px0'+a]/z['pz0'+a]-tx[z.index]).to_numpy(); ky=(z['py0'+a]/z['pz0'+a]-ty[z.index]).to_numpy(); m=(abs(z['px0'+a]/z['pz0'+a])<.5).to_numpy()&(abs(z['py0'+a]/z['pz0'+a])<.5).to_numpy(); P=z['plas_bar_eV'+a].to_numpy()[m]; kx,ky=kx[m],ky[m]; ke=z['ke0'+a].to_numpy()[m]; D=d['pmv'+a].to_numpy()
    for lo,hi in ((0,1),(0,.25),(.25,.5),(.5,.75),(.75,.97)):
        i=(D>=np.quantile(D,lo))&(D<=np.quantile(D,hi)); s=(P>=np.quantile(P,lo))&(P<=np.quantile(P,hi)); dx,dy=rob(d['k'+a][i]),rob(d['ky'+a][i]); sx,sy=[np.hypot(rob(k[s]),x*1e3) for k,x in zip((kx,ky),r)]; n=i.sum(); R.append(dict(exit=a,q=f'{lo}-{hi}',n=n,x_data=dx,ex=dx/np.sqrt(n)*1.0,x_sim=sx,y_data=dy,y_sim=sy,true_x=rob(kx[s]),scat_x=(dx**2-(r[0]*1e3)**2)/rob(kx[s])**2,scat_y=(dy**2-(r[1]*1e3)**2)/rob(ky[s])**2,ke=ke[s].mean()))
R=pd.DataFrame(R); print(R.round(2).to_string()); R.round(3).to_csv('kink2.csv',index=False)
