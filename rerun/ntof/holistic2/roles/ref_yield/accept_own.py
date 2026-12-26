"""accept_own.py -- triggers per 12B decay in the capsule from independent Geant4 files: geant's reduced tables (b12test 6e6 at (10,4.5); caps 2e6 at (6,0)) and the light sums of escale r1-4 (10,4.5) and yield c1-4 (6,0); scint_cal of main. Then decays per 7e12 protons from two trigger counts. -> accept_own.csv"""
import glob,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; Gd='/media/ucla/work/ntof_pass2/holistic2/geant/'; L='/media/dylan/data/x17/holistic2/'
def light(p): 
    fs=sorted(glob.glob(p)); x=np.concatenate([np.fromfile(f,'f4')[:None] for f in fs]).reshape(-1,29); n=sum(int(open(f.replace('_light.f32','_n.txt')).read()) for f in fs); return x[:,1],x[:,[3,10]],x[:,[17,20,23,26]],n
def tab(fs,n): d=pd.concat([pd.read_parquet(f,columns=['arm','pL','pR','g0','g1','g2','g3']) for f in fs]); return d.arm.to_numpy(),d[['pL','pR']].to_numpy(float),d[['g0','g1','g2','g3']].to_numpy(float),n
T={'geant b12test (10,4.5)':tab(sorted(glob.glob(Gd+'sim/b12test/kt_*_arms.parquet')),6e6),'geant caps (6,0)':tab([Gd+'tables/arms_caps.parquet'],2e6),'escale r1-4 (10,4.5)':light(L+'escale/sim/r[1-4]_light.f32'),'yield c1-4 (6,0)':light(L+'yield/sim/c[1-4]_light.f32'),'yield q12 (12,6)':light(L+'yield/sim/q12_light.f32')}
R=[]
for nm,(a,p,w,n) in T.items():
    for arm in ARM:
        m=a==G4[arm]; r=np.random.default_rng(3); P=np.stack([S.smear_mV(p[m,k],f'{arm}{k+1}',r) for k in(0,1)],1); W=np.stack([S.smear_wall_mV(w[m,k],f'{arm}{k+1}',r) for k in range(4)],1)
        for ec in('hw',3.3,5.):
            c=np.array([S.edge(f'{arm}{b}') if ec=='hw' else max(float(S.plastic_mV(ec,f'{arm}{b}')),S.edge(f'{arm}{b}')) for b in(1,2)]); we=np.array([S.edge(f'W{arm}{g}') for g in(1,2,3,4)]); k=((P>c).any(1)&(W>we).any(1)).sum(); R.append(dict(sample=nm,arm=arm,E=str(ec),p1000=1e3*k/n,err=1e3*k**.5/n))
R=pd.DataFrame(R); R.to_csv('accept_own.csv',index=False); q=R.pivot(index=['E','sample'],columns='arm',values='p1000'); q['sum']=q.sum(axis=1); q['AD/BC']=(q.A+q.D)/(q.B+q.C); print(q.round(2).to_string())
Y=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/yield/arms2_right_tables_new.csv'); Y=Y[(Y.bar=='arm')&(Y.sel=='all')&(Y.E.astype(str)=='hw')].set_index('arm').rate; print('yield rates',Y.round(2).to_dict(),Y.sum().round(1))
