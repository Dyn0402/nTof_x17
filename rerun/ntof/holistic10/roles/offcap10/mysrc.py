"""mysrc.py <seed> <N> <M|G> [halo] -- capture points of ROOM1231 (gamma10's a3/eh runs) between 2.8 and 20 ms, all elements but H (no tracks from 2.2 MeV photons in five runs), sampled for tracks: W x sqrt(track probability by region and distance); photons as gamma10 (measured lines or list of 11.4.3)"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic10/gamma10'); import os; os.chdir('/media/ucla/work/ntof_pass2/holistic10/gamma10'); import src; src.T='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/offcap10/'
sd,N,s=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; HL='halo' in sys.argv[4:]; NEAR='near' in sys.argv[4:]; OUT='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/offcap10/run/'; P=src.points2('3he',HL); P['idx']=np.arange(len(P)); P=P[(P.t>2.8e6)&(P.Z!=1)&(P.W>0)].reset_index(drop=True); D=np.sqrt(P.x**2+P.y**2+P.z**2).to_numpy(); r=np.random.default_rng(sd)
near=np.interp(D,[0,200,300,400,600,1000,2000,5000,1e4],[4e-4,3.5e-4,2.5e-4,1.5e-4,7e-5,5e-5,8e-6,1.2e-6,2e-7]); reg=P.reg.to_numpy(); p=np.where(reg==0,1e-3,near); p=np.where(np.isin(reg,(2,3,4)),near*.7,p); p=np.where(reg==6,near*.2,p); W=P.W.to_numpy(); q=W*np.sqrt(p); C=P.name.str.startswith('He3Cap').to_numpy(); q=np.where((D<1300)&~C&(reg>0),q,0) if NEAR else q; q/=q.sum(); i=r.choice(len(P),N,p=q); w=W[i]/(N*q[i]); Z=P.Z.to_numpy()[i]; ph=np.empty(N,object)
for z in np.unique(Z):
    m=np.flatnonzero(Z==z); L=src.lists(s,int(z)) or src.lists('G',26)
    for a,b in zip(m,src.draw(L,len(m),r)): ph[a]=b[b>.25]
k=np.flatnonzero([len(b)>0 for b in ph]); x=P[['x','y','z','t']].to_numpy(); f=f'{OUT}src_3he_{s}_{sd}'
with open(f+'.bin','wb') as o:
    for a in k: o.write(np.r_[x[i[a]],len(ph[a]),ph[a]].astype('<f4').tobytes())
np.savez(f+'.npz',w=w[k],Z=Z[k],reg=reg[i][k],t=x[i,3][k],pt=P.idx.to_numpy()[i][k],vol=P.vol.to_numpy()[i][k],x=x[i][k,:3]); print('N',len(k),'sum w',w.sum(),'true',W.sum(),'mix',np.bincount(reg[i],minlength=8),'top names',P.name[P.reg==7].value_counts().head(12).to_dict())
