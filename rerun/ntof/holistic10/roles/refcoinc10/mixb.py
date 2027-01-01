"""mixb.py -- late hard pulses as a mixture of 12B in the capsule and 12B born in the bars (own Geant4): (1) fraction from the own-arm wall alone, (2) fraction from the partners; partner groups and partner energies then compared"""
import sim,numpy as np,pandas as pd,uproot,json; from lib10 import *; r=np.random.default_rng(1); G={}
for m in('b12cap','b12bar','b12liq'):
    try: x=uproot.open(sim.B+f'g_{m}_1_clu.root')['clu'].arrays(['ev','arm','p','g'],library='np')
    except Exception as e: print(m,'not ready'); continue
    arm=x['arm'].astype(int); n=0;ow=0; Y=np.zeros((2,4)); N=np.zeros(2); H=0
    for _ in range(5):
        p,g=sim.smear(x,r,'prod'); cnt=np.c_[(p>.5).sum(1),(g>.3).sum(1)]; c2=np.c_[(p>2.5).sum(1),(g>.3).sum(1)]
        for b in(0,1):
            T=np.flatnonzero((p[:,b]>3)&(p[:,b]<7)); o=(g[T]>.15).any(1).astype(int); q=sim.part(x['ev'],arm,cnt,T); H+=sim.part(x['ev'],arm,c2,T)[:,0].sum()
            for w in(0,1): N[w]+=(o==w).sum(); Y[w]+=q[o==w].sum(0)
    G[m]=dict(N=N/5,Y=Y/5,H=H/5); print(m,'hard tags',N.sum()/5,'with own wall %.3f'%(N[1]/N.sum()),'partners without / with own wall',np.round(100*Y/N[:,None],2).tolist(),'P nb > 2.5 per 100 tags %.3f'%(100*H/N.sum()))
# data, late, cosmics removed (own-wall share of cosmic tags measured in the beam-off runs)
N=np.zeros(2);Y=np.zeros((2,4));V=Y.copy();live=0
def own(d,T,ct):
    C=d['C'].astype(int); o=np.zeros(len(T),int)
    for a in range(4): q=d['K'][(C>=8)&((C-8)//4==a)&(d['E']>.15)]; m=np.flatnonzero(ct//2==a); o[m]=np.searchsorted(q,d['K'][T[m]]+40)>np.searchsorted(q,d['K'][T[m]]-40)
    return o
def add(d,o,N,Y,V,sg,sel=None):
    T,i,j,dt=pairs(d,sel=sel); C=d['C'].astype(int); w=own(d,T,C[T]); x=dt-o[C[T[i]],C[j]]; k=kind(C[T[i]],C[j]); on=np.abs(x)<W
    for a in(0,1):
        N[a]+=sg*(w==a).sum()
        for z in range(4): c=(on&(w[i]==a)&(k==z)).sum(); Y[a,z]+=sg*c; V[a,z]+=sg*sg*c
for s in(224570,224600): d=load(s); o,_=offs(d); add(d,np.nan_to_num(o),N,Y,V,1.,lambda t:(t>40)&(t<79)); live+=int(d['nL'])*.039
print('late 40-79 raw',N,Y.tolist()); oc=np.nan_to_num(np.load('run/off_cos.npy')); Lc=0; Nc=np.zeros(2);Yc=np.zeros((2,4));Vc=Yc.copy()
for s in(224678,224679,224680,224681,224682,224683): d=load(s); m=(d['K']%1e9)>5e6; nl=int(d['nL']); d={k:d[k][m] for k in('K','C','E','T')}; add(d,oc,Nc,Yc,Vc,1.); Lc+=nl*.0749
f=live/Lc; N=N-f*Nc; Y=Y-f*Yc; V=V+f*f*Vc; print('cosmic own wall %.3f'%(Nc[1]/Nc.sum()),'| late without cosmics: tags',N.round(),'own wall %.3f'%(N[1]/N.sum()),'partners per 100, without / with own wall',np.round(100*Y/N[:,None],2).tolist()); sh=Y.sum(0)/N.sum(); e=np.sqrt(V.sum(0))/N.sum()
c,b=G['b12cap'],G['b12bar']; wc,wb=c['N'][1]/c['N'].sum(),b['N'][1]/b['N'].sum(); wd=N[1]/N.sum(); f1=(wc-wd)/(wc-wb); sc,sb=c['Y'].sum(0)/c['N'].sum(),b['Y'].sum(0)/b['N'].sum(); ee=np.hypot(e,.1*sb*.3); f2=((sh-sc)*(sb-sc)/ee**2).sum()/((sb-sc)**2/ee**2).sum(); ef=1/np.sqrt(((sb-sc)**2/ee**2).sum()); chi=((sh-sc-f2*(sb-sc))**2/ee**2).sum()
print('bar-born fraction from the own wall %.3f ; from the partners %.3f +- %.3f, chi2 %.1f for 3 (10 %% on the simulated shares)'%(f1,f2,ef,chi)); print('data',np.round(100*sh,2),'+-',np.round(100*e,2),'capsule only',np.round(100*sc,2),'mixture',np.round(100*(sc+f2*(sb-sc)),2)); json.dump(dict(data=(100*sh).tolist(),e=(100*e).tolist(),cap=(100*sc).tolist(),bar=(100*sb).tolist(),f_wall=float(f1),f_partner=float(f2),ef=float(ef),chi2=float(chi)),open('mixb.json','w'))
if 'b12liq' in G:
    from scipy.optimize import nnls
    l=G['b12liq']; f=lambda g:np.r_[g['N'][1]/g['N'].sum(),g['Y'][0]/g['N'].sum(),g['Y'][1]/g['N'].sum()]; M=np.c_[f(c),f(b),f(l)]; y=np.r_[N[1]/N.sum(),Y[0]/N.sum(),Y[1]/N.sum()]; er=np.r_[.01,np.sqrt(V[0])/N.sum(),np.sqrt(V[1])/N.sum()]
    for it in range(3):
        mod=M@(nnls(np.r_[M/er[:,None],[[1e3]*3]],np.r_[y/er,1e3])[0]); er=np.hypot(np.r_[.02,np.sqrt(V[0])/N.sum(),np.sqrt(V[1])/N.sum()],np.r_[0,.1*mod[1:]])
    w=nnls(np.r_[M/er[:,None],[[1e3]*3]],np.r_[y/er,1e3])[0]; print('capsule, bars, liquids tag fractions',w.round(3),'chi2 %.1f for %d'%((((y-M@w)/er)**2).sum(),len(y)-2)); print('data ',np.round(100*y,2)); print('model',np.round(100*(M@w),2)); print('tags per decay capsule %.4f bars %.3f liquids %.4f'%(c['N'].sum()/700000,b['N'].sum()/150000,l['N'].sum()/200000))
    nt=127000/.3435/3000/(1409+1301)*3000
