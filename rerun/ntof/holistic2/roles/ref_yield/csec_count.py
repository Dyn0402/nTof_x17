"""csec_count.py -- plain count of found second tracks (f < 0.85) per 1e5 events with a found track, in the digitised 12B sample (drawn pose), then with every event weighted to the birth density at beam offset (10,4.5) (cells of azimuth x height around the capsule axis; both densities from electrons that leave a >= 20 mm track in ANY chamber). -> csec_count.csv"""
import sys,glob; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; from q3 import *; import numpy as np,pandas as pd
D='/media/ucla/work/ntof_pass2/holistic/digi/'; Hh='/media/ucla/work/ntof_pass2/holistic/close/pairb_digi.parquet'
C=['event','arm','track','file','op','ov','ox','oy','oz','w_min','w_max','u0','v0','w0','px0','py0','pz0','wall_bar_eV','plas_bar_eV','plas_eV','wall_eV']; L=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet')): L.append(pd.read_parquet(f,columns=C,filters=[('ov','==','He3Cap_CFRP'),('op','==','Radioactivation')]))
q=prep(pd.concat(L,ignore_index=True)); print('drawn births',len(q),q[['ox','oy','oz']].describe().loc[['mean','min','max']].round(1).to_string())
def loc(x,y,z,p): AX=np.array([p[3],1,p[4]]); AX/=np.linalg.norm(AX); d=np.c_[x,y,z]-np.array(p[:3]); s=d@AX; r=d-s[:,None]*AX; return np.degrees(np.arctan2(r[:,2],r[:,0]))%360,s
s0=q.oy.min(); n=pd.read_parquet('cache/sim_q10.parquet',columns=['ox','oy','oz','tu','tv']); n=n[(n.tu.abs()<.5)&(n.tv.abs()<.5)]; pn,sn=loc(n.ox,n.oy,n.oz,(-15.2,-35,-8.1,-.02,.111)); print('height range drawn',np.percentile(q.oy,[0,1,50,99,100]).round(1),'posed',np.percentile(sn,[0,1,50,99,100]).round(1))
sh=0; cell=lambda p,s:(p//15).astype(int)*7+np.clip(((s+35)//12).astype(int),0,6)
i=q[q.ins]; c0=np.bincount(cell(np.degrees(np.arctan2(i.oz,i.ox)).to_numpy()%360,i.oy.to_numpy()),minlength=168); c1=np.bincount(cell(pn,sn),minlength=168); r=(c1/c1.sum())/np.maximum(c0/c0.sum(),1e-9); r[c0<20]=0; print('part of the new density in empty cells',c1[c0<20].sum()/c1.sum(),'weights 5/50/95',np.percentile(np.repeat(r,c0),[5,50,95]).round(2))
b=q.sort_values('wall_eV').drop_duplicates(['file','event'],keep='last').set_index(['file','event'])[['ox','oy','oz']]; out=[]
DATA=dict(A=(296.,5.9),C=(349.9,6.4)); RF=dict(A=228.71/247.5,C=1.)   # data of csecond (final_steps)
X=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/csecond/accept.csv')
for a in 'AC':
    E=pd.read_parquet(D+f'sim_events_{a}.parquet'); s=pd.read_parquet(D+f'sel_{a}.parquet',columns=['key','kind','file','event']); N=pd.read_parquet(D+f'truth_{a}.parquet').kind.value_counts(); w=N/s.kind.value_counts(); E=E.merge(s[['key','file','event']],on='key').join(b,on=['file','event']); E['w']=E.kind.map(w); print(a,'events without a wrap birth',E.ox.isna().mean().round(4)); ok=E.ox.notna(); E['g']=0.; E.loc[ok,'g']=r[cell(np.degrees(np.arctan2(E.oz[ok],E.ox[ok])).to_numpy()%360,E.oy[ok].to_numpy())]; m=E.g[ok].mean(); E.loc[~ok,'g']=1.
    p=pd.read_parquet(Hh,columns=['arm','key','fm','s','kind'] if 'kind' in pd.read_parquet(Hh).columns else ['arm','key','fm','s']); p=p[(p.arm==a)&(p.fm<.85)].drop_duplicates('key')[['key','s']].merge(E,on='key'); f=X[X.arm==a]; fac=np.nan_to_num(f.factor.to_numpy(),nan=1.)[np.clip(np.digitize(p.s,[0,12,24,40,80,120,200,400])-1,0,6)]
    for nm,g in(('drawn',1.),('posed (10,4.5)',None)):
        ge=E.g if g is None else 1.; gp=p.g if g is None else 1.; W=(p.w*gp*fac); den=(E.w*ge*(E.nr>=1)).sum(); ex=1e5*W.sum()/den*1.03; er=ex*np.sqrt((W**2).sum())/W.sum(); y,ey=DATA[a]; out.append(dict(arm=a,pose=nm,found=len(p),expected=ex,err=er,data=y,ratio=y/ex,ratio_err=y/ex*np.hypot(er/ex,ey/y)))
O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('csec_count.csv',index=False)
for nm in O.pose.unique(): z=O[O.pose==nm].set_index('arm').ratio; print(nm,'C/A of the ratios %.3f'%(z.C/z.A))
# second way: true pairs of the posed sample, own arm
G='/media/ucla/work/ntof_pass2/holistic2/geant/sim/b12test/'; T=[]
for k,f in enumerate(sorted(glob.glob(G+'kt_00?_tracks.parquet'))):
    t=pd.read_parquet(f,columns=['event','arm','u','v','w','tu','tv','full','own_p']); t=t[t.full]; m=pd.read_parquet(f.replace('tracks','arms'),columns=['event','arm','wall_max','plas_max']); t=t.merge(m,on=['event','arm']); t['um']=t.u+t.tu*(35.1-t.w); t['vm']=t.v+t.tv*(35.1-t.w); t['file']=k; T.append(t)
t=pd.concat(T); t['ins']=(t.tu.abs()<.5)&(t.tv.abs()<.5); t['up']=t.um+t.tu*(413-239.6); t['uw']=t.um+t.tu*(331-239.6); t['plas_eV']=t.own_p; t['plas_bar_eV']=1e6*t.plas_max; t['wall_bar_eV']=1e6*t.wall_max; B=[0,12,24,40,80,120,200,400]; q['plas_eV']=q.plas_eV.fillna(0)
L=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet')): L.append(pd.read_parquet(f,columns=[c for c in C if c not in('op','ov')],filters=[('arm','>=',2)]))
d=prep(pd.concat(L,ignore_index=True))
def sep(Q,a):
    Q=Q[Q.arm==dict(A=2,C=3)[a]]; f=strata(Q,a); z=Q[Q.ins].merge(f[f.kind=='pair'].reset_index()[['file','event','arm']],on=['file','event','arm']); g=z.groupby(['file','event','arm']); s=np.maximum(g.um.max()-g.um.min(),g.vm.max()-g.vm.min()); return len(f),np.histogram(s,B)[0]
for a in 'AC': n0,h0=sep(d,a); n1,h1=sep(t,a); f=X[X.arm==a]; eff=f.found_kept_per_true_pair.to_numpy()*h0.sum()/np.maximum(h0,1); k=f.factor.fillna(1).to_numpy(); e0,e1=1e5*(h0*eff*k).sum()/n0,1e5*(h1*eff*k).sum()/n1; print(a,'true pairs drawn %.3f %% posed %.3f +- %.3f %%'%(100*h0.sum()/n0,100*h1.sum()/n1,100*h1.sum()**.5/n1),h0,h1,'found pairs per 1e5 tracked: drawn %.1f posed %.1f ratio %.3f'%(e0,e1,e1/e0))
