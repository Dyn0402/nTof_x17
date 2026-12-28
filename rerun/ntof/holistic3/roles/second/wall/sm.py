"""sm.py -- measured resolution (escale tables) instead of 6 %/sqrt(E): arrays p [n,2], g [n,4] MeV, arm (Geant4 order DBAC) -> E of the larger bar, hit (wall edge of each group)"""
import sys,numpy as np; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
def sm(p,g,arm,seed=7,wscale=1.):
    rng=np.random.default_rng(seed); E=np.zeros(len(p)); h=np.zeros(len(p),bool); gg=np.zeros((len(p),4))
    for i,a in enumerate('DBAC'):
        k=arm==i
        if not k.any(): continue
        E[k]=np.stack([SC.plastic_MeV(SC.smear_mV(p[k,j],f'{a}{j+1}',rng),f'{a}{j+1}')[0] for j in(0,1)],1).max(1); m=np.stack([SC.smear_wall_mV(g[k,j]*wscale,f'{a}{j+1}',rng) for j in range(4)],1); h[k]=(m>[SC.edge(f'W{a}{j+1}') for j in range(4)]).any(1); gg[k]=np.stack([SC.wall_MeV(m[:,j],f'{a}{j+1}')[0] for j in range(4)],1)
    return E,h,gg
