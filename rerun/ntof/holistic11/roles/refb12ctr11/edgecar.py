"""edgecar.py -- 12B atoms per 7e12 protons from ROOM1231 with full transport: in-beam runs (n_, h_, b_) and the edge runs (en_, eh_: S2_rest, all neutrons outside the beam), from the carbon track lengths _car.csv.
Same cross section for all: TALYS (sigma_np.csv, as halo.py), TENDL shape; above 200 MeV the value at 200 MeV. -> edgecar.csv"""
import os,sys,glob,numpy as np,pandas as pd; from collections import defaultdict
H='/media/ucla/work/ntof_pass2/'; sys.path[:0]=[H+'holistic3/room']; cwd=os.getcwd(); os.chdir(H+'holistic3/room'); import ana; os.chdir(cwd)
F=H+'holistic2/geant/field/'; X={n:pd.read_csv(F+f) for n,f in(('talys','sigma_np.csv'),('tendl','sigma_np_tendl.csv'))}
sg=lambda E,n:np.interp(E,X[n].E_MeV,X[n].sigma_mb,left=0,right=X[n].sigma_mb.iloc[-1])*(E>13.6)*1e-3
D=H+'holistic10/room10/eos/prod/'; J={}
for l in open(H+'holistic10/room10/condor/prod.sub'):
    f=l.split()
    if len(f) in(7,8) and f[1].isdigit(): J[f[0]]=dict(n=int(f[1]),lo=float(f[3]),hi=float(f[4]),opt=f[-1])
CL=lambda v:'wall' if v=='PlasticScint' else 'bar' if v.startswith('BackScint') and 'Tape' not in v else 'liquid' if v=='LiqScint_1' else 'vessel' if v=='LS_VesselCFRP' else 'capsule' if v.startswith('He3Cap') else 'other'
O=[]
for pre in('n_','b_','h_','en_','eh_'):
    K={t:j for t,j in J.items() if t.startswith(pre) and j['hi']>1.1e6 and os.path.exists(D+t+'_car.csv')}; n=defaultdict(int)
    for j in K.values(): n[j['lo']]+=j['n']
    T=[]
    for t,j in K.items():
        q=pd.read_csv(D+t+'_car.csv'); w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; E=10**((q.eb+.5)/20); q['c']=q.name.map(CL)
        for s in X: q[s]=q.atoms_per_b*sg(E,s)*w
        q['lo']=j['lo']; q['nj']=j['n']/n[j['lo']]; T.append(q.groupby(['c','lo','nj'])[['talys','tendl']].sum().reset_index().assign(job=t))
    T=pd.concat(T)
    for c,g in T.groupby('c'):
        e2=0
        for _,h in g.groupby('lo'): N=len(h); e2+=h.talys.var()*N if N>1 else 0
        O.append(dict(run=pre[:-1],jobs=len(K),cls=c,talys=g.talys.sum(),e_mc=e2**.5,tendl=g.tendl.sum()))
O=pd.DataFrame(O); O.to_csv('edgecar.csv',index=False); print(O[O.cls!='other'].round(2).to_string()); 
s=np.load(H+'holistic3/room/src/S2_rest.npy'); print('S2_rest n>13.6:',((s['pdg']==2112)&(s['E']>13.6)).sum(),'w',s['w'][(s['pdg']==2112)&(s['E']>13.6)].sum(),'max E',s['E'].max())
