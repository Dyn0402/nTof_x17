"""acc.py -- X17 acceptance per 1000 decays (two chambers, trigger, efficiencies, vertex cut) against the extra Gaussian angle error on top of the beam-off muon errors: 0, 17 (digitised single 12B electrons, 6-13 MeV: at most ~12), 43 mrad (pairs2) -> acc.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); sys.argv=['x']; os.chdir(P2)
from simlib import *; from model2 import EFFD; sh=pd.read_csv('share.csv').set_index('arm').share; EFF={a:min(EFFD[a]/(.82*sh[a]),1.) for a in 'ABCD'}; O=[]; l=np.array(list(L))
for k in ('x17t','x17p'):
    d,N=read(runs(k+'_*'),seed=7); j=twoarm(d); a1,a2=l[j.arm1.to_numpy()],l[j.arm2.to_numpy()]; e=np.array([EFF[x]*EFF[y] for x,y in zip(a1,a2)]); ac=np.isin(a1,('A','C'))&np.isin(a2,('A','C'))
    for s in (0.,.012,.017,.043):
        m=smear(j,'cos',s,rep=20); w=(m.w*(j.h.to_numpy()*e)[m.k]).to_numpy(); g=m.sig.to_numpy(); O.append(dict(source=k,s_mrad=1e3*s,all=1e3*w[g].sum()/N,AC=1e3*w[g&ac[m.k]].sum()/N,e_AC=1e3*np.sqrt((np.bincount(m.k[g&ac[m.k]],w[g&ac[m.k]])**2).sum())/N))
os.chdir(HERE); O=pd.DataFrame(O); O.to_csv('acc.csv',index=False); print(O.round(3).to_string())
