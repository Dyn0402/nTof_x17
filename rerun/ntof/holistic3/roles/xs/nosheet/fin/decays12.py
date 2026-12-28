"""decays12.py -- 12B decays per 7e12 protons from the counted triggers, with the acceptance of each capsule shape (sim/*_arms.parquet, Geant4 11.4.3), method and outside 12B as in holistic2/yield/poses.py; acceptance by birth place. -> accept12.csv, decays12.csv, accept_parts.csv"""
import glob,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
import os; NEW=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/escale/tables/plastic.csv').set_index('bar'); S.P=NEW if os.environ.get('SCALE','new')=='new' else S.P
Yd='/media/ucla/work/ntof_pass2/holistic2/yield/'; ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; Y=pd.read_csv(Yd+'arms2_right_tables_new.csv'); Y['E']=Y.E.astype(str); Y=Y[(Y.bar=='arm')&(Y.sel=='all')].set_index(['arm','E'])
OUT=pd.read_csv(Yd+'outside.csv'); OUT['E']=OUT.E.astype(str); q=OUT.groupby(['E','arm']).field.sum(); kk=.154*Y.xs('hw',level='E').rate.sum()/q['hw'].sum(); pose=np.array([-14.78,-35,-9.51]); u=np.array([-.0489,1,.1594]); u/=np.linalg.norm(u); R=[];Q=[]
for c in('drawn','meas','pubd','A2','B2'):
    n=0;A=[]
    for j,f in enumerate(sorted(glob.glob(f'../sim/{c}_*_n.txt'))):
        k=int(open(f).read()); n+=k; a=pd.read_parquet(f.replace('_n.txt','_arms.parquet')); e=pd.read_parquet(f.replace('_n.txt','_events.parquet'),columns=['event','x','y','z']); a=a.merge(e,on='event'); A.append(a)
    if not n: continue
    A=pd.concat(A); A['s']=(A[['x','y','z']].to_numpy()-pose)@u; v=pd.read_csv(f'../../new/v_{c}.csv'); fr=np.bincount(np.digitize((v[['x_mm','y_mm','z_mm']].to_numpy()-pose)@u,(-20,20,35)),minlength=4)/len(v)
    for arm in ARM:
        a=A[A.arm==G4[arm]]; r=np.random.default_rng(3); K=4; P=np.concatenate([np.stack([S.smear_mV(a[k].to_numpy(float),f'{arm}{i+1}',r) for i,k in enumerate(('pL','pR'))],1) for _ in range(K)]); W=np.concatenate([np.stack([S.smear_wall_mV(a[f'g{i}'].to_numpy(float),f'{arm}{i+1}',r) for i in range(4)],1) for _ in range(K)]); s=np.tile(a.s,K)
        for ec in('hw','3.3','5.0'):
            pc=np.array([S.edge(f'{arm}{b}') if ec=='hw' else max(float(S.plastic_mV(float(ec),f'{arm}{b}')),S.edge(f'{arm}{b}')) for b in(1,2)]); we=np.array([S.edge(f'W{arm}{g}') for g in(1,2,3,4)])*(1. if ec=='hw' else 1.15); h=(P>=pc).any(1)&(W>=we).any(1); acc=h.sum()/K/n; o=kk*q[(ec,arm)]; y=Y.loc[(arm,ec)]; R.append(dict(case=c,arm=arm,E=ec,acc1000=1e3*acc,acc_err=1e3*(acc/n)**.5,decays=(y.rate-o)/acc,N_per_case=n))
            if ec=='hw':
                b=np.bincount(np.digitize(s[h],(-20,20,35)),minlength=4)/K; Q+=[dict(case=c,arm=arm,part=p,share=fr[i],acc1000=1e3*b[i]/n/fr[i],err=1e3*b[i]**.5/n/fr[i]) for i,p in enumerate(('nose','barrel','shoulder','neck'))]
R=pd.DataFrame(R); Q=pd.DataFrame(Q); R.to_csv('decays12.csv',index=False); Q.to_csv('accept_parts.csv',index=False)
p=R.pivot(index=['E','case'],columns='arm',values='acc1000'); p['mean']=p.mean(axis=1); print('triggers per 1000 decays'); print(p.round(2).to_string()); d=R.pivot(index=['E','case'],columns='arm',values='decays'); d['mean']=d.mean(axis=1); d['rms_%']=100*d[list(ARM)].std(axis=1)/d['mean']; print('decays per 7e12 p'); print(d.round(1).to_string())
print('acceptance against the drawn capsule'); print((p/p.xs('drawn',level='case').reindex(p.index,level='E')).round(3).to_string()); print((Q.groupby(['case','part']).agg(share=('share','first'),acc=('acc1000','mean'),err=('err',lambda e:(e**2).sum()**.5/4)).round(3)).to_string())
