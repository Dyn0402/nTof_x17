"""val.py -- turned sample (r2_*, or r_t) against full Geant4 runs (true gate |tan| < .5): ordered neighbour pairs per 1e6 decays, share of vertex < 20 mm and 20-60 mm with muon errors, energies, opening angle. Errors per original decay."""
import sys,os,glob; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import simlib as S,numpy as np,pandas as pd; os.chdir(HERE); X3='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
unt=sorted(f[:-6] for f in glob.glob(HERE+'/sim/u2_*_n.txt')); full=[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob(HERE+'/sim/n12_*_n.txt')); rot=sorted(f[:-6] for f in glob.glob(HERE+'/sim/r2_*_n.txt')) or [HERE+'/sim/r_t']; R=[]
for nm,bs in (('full',full),('full, 12 g',[b for b in full if 'B2' in b or 'b12_' in b or 'n12_' in b]),('turned',rot),('not turned',unt)):
    if not bs: continue
    d,N=S.read(bs); j=S.twoarm(d); j=j[~((j.arm1+j.arm2==1)|(j.arm1+j.arm2==5))].reset_index(drop=True); j['dec']=j.id
    if 'turned' in nm: E=np.array([int(open(b+'_ne.txt').read()) for b in bs]); r=(j.id//10**8).to_numpy(); j['dec']=r*10**8+(j.id%10**8).to_numpy()%E[r]
    m=S.smear(j,'cos',0.,rep=20); V=m.sig.astype(int)*0; g=lambda w:(w.sum()/N*1e6,np.sqrt((w.groupby(j.dec).sum()**2).sum())/N*1e6)
    sig=pd.Series(np.bincount(m.k,m.w*m.sig,minlength=len(j)))*j.h; sb=pd.Series(np.bincount(m.k,m.w*m.sb,minlength=len(j)))*j.h
    R.append(dict(sample=nm,decays=N,rows=len(j),all='%.1f +- %.1f'%g(j.h),in20='%.1f +- %.1f'%g(sig),r30_60='%.1f +- %.1f'%g(sb),**{p:'%.1f +- %.1f'%g(j.h*(((j.arm1==a)&(j.arm2==b))|((j.arm1==b)&(j.arm2==a)))) for p,(a,b) in dict(AB=(2,1),BC=(1,3),AD=(2,0),CD=(3,0)).items()},ke1=j.ke1.mean(),ke2=j.ke2.mean(),ke2med=j.ke2.median(),open=m.open.mean()))
print(pd.DataFrame(R).round(2).to_string())
