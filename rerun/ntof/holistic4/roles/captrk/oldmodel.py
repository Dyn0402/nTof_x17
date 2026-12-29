"""oldmodel.py -- round-1 height fit (capsule_b12_fit.height) unchanged, on today's default tables, own-arm triggers or not, late fit with and without its nose component -> printed"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from height import *
for a in 'AC':
    T=Q.templates(a,np.random.default_rng(5)); F=lambda y,w:np.tensordot(BF.slices(y,w),T,1)+1e-9; yk,wk=BF.cap_profile(a); x,y,z,w=BF.source(0,0,0,0,0,0,0); H_=BF.hists(a); NL,bg=H_[(40,75)]; YC=np.arange(-60,1,2.)
    print(a,'late, wrap + nose %.1f'%par(YC,np.array([BF.like(NL,[F(y+q,w),F(yk+q,wk),bg])[0] for q in YC]))[0],'late, wrap only %.1f'%par(YC,np.array([BF.like(NL,[F(y+q,w),bg])[0] for q in YC]))[0],'captures',{k:round(par(YC,np.array([BF.like(H_[k][0],[NL,F(yk+q,wk),H_[k][1]])[0] for q in YC]))[0],1) for k in ((4,6),(6,9),(9,12),(12,16))},flush=True)
