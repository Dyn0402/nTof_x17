"""g4ana.py -- aimed counter electrons: signal cuts and side band as in the data (measured pose or no capsule), angles smeared by 25 mrad; per arm-born, spectrum weights: 12B as generated, or 'capt' = flat 4-7.7 MeV. -> g4.csv, g4_open.npz"""
import os,glob,sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from sept26_prelim_analysis.same_chamber_g4 import frame; from cross_tab import lines,CAP,AX
def prep(L):
    o=[]; L=L[(L.w_max-L.w_min)>=20]
    for a in (2,3):
        q=L[L.arm==a].copy(); d=np.c_[q.px0,q.py0,q.pz0]@frame(q,a)[0].T; q['ins']=(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5); o.append(q)
    q=pd.concat(o); q['f']=(q.wall_bar_eV>=.285e6)&(q.plas_bar_eV>=3.2e6); q['ev']=q.file.astype(str)+'_'+q.event.astype(str); q['trig']=q.groupby('ev').f.transform('any'); return q
E=np.arange(100,181,10.); rng=np.random.default_rng(4); O=[]; S={}; BW={}; TT=np.linspace(4,13.369,2000); b=np.sqrt(TT*TT+2*TT*.511)*(TT+.511)*(13.369-TT)**2
for lab,pat in (('counters, capsule','[wp][al]'),('counters, NO capsule','g[ap]'),('wall, capsule','wa'),('plastic, capsule','pl'),('liquid, capsule','ls'),('wall, NO capsule','ga'),('plastic, NO capsule','gp')):
    F=sorted(glob.glob(f'sim/{pat}?.parquet')); 
    if not F: continue
    q=prep(pd.concat([pd.read_parquet(f).assign(file=f) for f in F])); q=q[q.trig&q.ins].sort_values('ke0',ascending=False).drop_duplicates(['ev','arm']); j=q[q.arm==2].merge(q[q.arm==3],on='ev',suffixes=('1','2'))
    P=lambda s:j[[f'g{x}0{s}' for x in 'xyz']].to_numpy(float)
    def D(s): d=j[[f'p{x}0{s}' for x in 'xyz']].to_numpy(float); d/=np.linalg.norm(d,axis=1)[:,None]; d+=rng.normal(size=d.shape)*.025; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((P(s)*d).sum(1))[:,None]
    doca,V,c=lines(P(1),D(1),P(2),D(2)); op=np.degrees(np.arccos(np.clip(c,-1,1))); v=V-CAP; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); g=(doca<20)&(abs(v[:,1])<45); s=g&(vax<20); sb=g&(vax>30)&(vax<60)
    ent=np.where(j.vtx_z1>0,'A','C'); wal=(j.wall_bar_eV1>.15e6)&(j.wall_bar_eV2>.15e6)
    for sp in ('12B','capt'):
        w=j.wt1.to_numpy().copy()
        if sp=='capt': t=j['T1'].to_numpy(); w=w*np.where(t<7.7,1/np.interp(t,TT,b/b.max()),0)
        def y(m): return w[m].sum(),(w[m]**2).sum()**.5
        a,ea=y(s); z,ez=y(sb); h,eh=y(s&(op>109)&(op<150)); hb,eb=y(sb&(op>109)&(op<150)); O.append(dict(src=lab,spec=sp,n_sig=s.sum(),n_sb=sb.sum(),n_109=(s&(op>109)&(op<150)).sum(),sig_sb=a/z,e1=a/z*np.hypot(ea/a,ez/z),r109=h/z,e2=h/z*np.hypot(eh/max(h,1e-9),ez/z),sb109=hb/z,dT=np.average((j.t_wall1-j.t_wall2)[s&wal&(ent=='A')]) if (s&wal&(ent=='A')).any() else np.nan,both_walls=(w*(s&wal)).sum()/a,vsum=j.plas_bar_eV1[s].gt(6.5e5).mul(j.plas_bar_eV2[s].gt(6.5e5)).mean()))
        bs=j.wt1.to_numpy()*0+w; zb=(bs*(sb&wal)).sum(); BW[f'{lab}|{sp}']=np.array([[(bs*(s&wal&(op>a)&(op<=c))).sum()/zb,((bs*(s&wal&(op>a)&(op<=c)))**2).sum()**.5/zb,(s&wal&(op>a)&(op<=c)).sum()] for a,c in((109,150),(150,160),(160,180))])
        S[f'{lab}|{sp}']=np.histogram(op[s],E,weights=w[s])[0]/z; S[f'{lab}|{sp}|e']=np.histogram(op[s],E,weights=w[s]**2)[0]**.5/z; S[f'{lab}|{sp}|sb']=np.histogram(op[sb],E,weights=w[sb])[0]/z
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('g4.csv',index=False); np.savez('g4_open.npz',**S); np.savez('g4_bw.npz',**BW)
for k,v in S.items():
    if '|e' not in k: print(k,v.round(3))
