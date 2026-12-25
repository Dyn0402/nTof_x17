import sys,numpy as np,pandas as pd; from pathlib import Path; sys.path.insert(0,'.'); from sept26_prelim_analysis import same_chamber_g4 as G
W=Path('/media/ucla/work/ntof_pass2'); import json
for n,p in (('old',W/'g4_sim/same_arm/parts'),('casc only',W/'g4lib2/parts_casc'),('mech only',W/'g4lib2/parts_mech'),('new',W/'g4lib2/parts_lib')):
    L,C=G.load(p); L=L[(L.w_max-L.w_min)>=20]; Q=[]
    for arm in range(4):
        Ro,t,_=G.frame(L,arm); q=L[L.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q=q[(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5)]; Q.append(q)
    Q=pd.concat(Q); K=['file','event','arm']; g=Q.groupby(K).agg(k=('track','size'),w=('wall_eV','max'),p=('plas_eV','sum'),pm=('plas_eV','max'))
    if 'plas_bar_eV' in Q: g['b']=Q.groupby(K).plas_bar_eV.max(); g['wb']=Q.groupby(K).wall_bar_eV.max()
    o=[]
    for lab,w,p in (('0.5 MIP',.2376e6,1.675e6),('edges',.285e6,3.2e6)):
        m=(g.w>=w)&(g.p>=p); r=(g.k[m]>=2).mean(); o.append(r); s=f'{lab}: n {m.sum()} pairs {(g.k[m]>=2).sum()} r2 {100*r:.2f} +- {100*(r/m.sum())**.5:.2f}'
        if 'b' in g: mb=(g.wb>=w)&(g.b>=p); s+=f' | bar sums {100*(g.k[mb]>=2).mean():.2f}'
        print(n,s)
    print('   ratio edges/0.5 MIP %.2f'%(o[1]/o[0]))
