import pandas as pd,numpy as np
r=pd.read_parquet('rest2.parquet'); near=(r.doca<20)&(r.vax<60); z0=r[near].groupby('lab').late.median(); r['dl']=r.late-r.lab.map(z0); B=np.arange(-4.5,7.6,1.)
SG={'DA':1,'DC':-1,'AB':1,'AD':-1,'CD':1,'CB':-1,'BA':-1,'BC':1}; r['m2']=r.c2*r.lab.map(lambda l:SG[l[2]+l[0]]); r['wp']=np.where(np.abs(r.sx)>.5,1,0); tw=lambda l:0
def sh(nm,k): z=r.dl[k&(r.dl.abs()<8)]; print('%-34s n %4d mean %+.2f +- %.2f median %+.2f'%(nm,len(z),z.mean(),z.std()/len(z)**.5,z.median()),np.histogram(z,B)[0])
print(B); sh('near (reference)',near); f=(r.doca>40)|(r.vax>100); sh('far',f)
for a,b in ((-1e9,-60),(-60,-20),(-20,20),(20,60),(60,150),(150,1e9)): sh('line-2 offset toward trigger %g..%g'%(a,b),(r.m2>=a)&(r.m2<b)&~near)
for a,b in ((0,45),(45,60),(60,90),(90,130),(130,181)): sh('place angle %d-%d'%(a,b),(r.phi>=a)&(r.phi<b)&~near)
sh('plastic of arm 2 > 30',f&(r.pl2>30)); sh('height of place |y|<60',f&(r.sy.abs()<.25)); sh('height > ',f&(r.sy.abs()>.45))
for l in sorted(r.lab.unique()): sh(l+' far',f&(r.lab==l))
import os,sys; H=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic6/neigh/sim'); import glob; O=[]
for b in sorted(f[:-6] for f in glob.glob('r2_*_n.txt'))[:20]: a=pd.read_parquet(b+'_arms.parquet',columns=['event','arm','t_wall']); a['b']=b; O.append(a)
a=pd.concat(O).set_index(['b','event','arm']).t_wall; os.chdir(H); j=pd.read_parquet('j_r2.parquet'); BS=sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic6/neigh/sim/r2_*_n.txt')); rn=(j.id//10**8).to_numpy(); ev=(j.id%10**8).to_numpy(); nm=[os.path.basename(BS[q]) for q in rn]
t=[a.reindex(pd.MultiIndex.from_arrays([nm,ev,j['arm'+i].to_numpy()])).to_numpy() for i in '12']; d=t[1]-t[0]; k=np.isfinite(d)&(np.abs(d)<8); print('Geant4 true t2-t1',k.sum(),'mean %.2f median %.2f'%(d[k].mean(),np.median(d[k])),np.histogram(d[k],B)[0])
