"""size.py -- statistical error of the old room runs per energy decade and observable, and the smallest number of jobs that reaches a target error (Neyman allocation)"""
import sys,os,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic9/refsoft'); os.chdir('/media/ucla/work/ntof_pass2/holistic9/refsoft')
from ntof_calorimetry import scint_cal as sc
import e2
D=[('th',.001,2),('e0',2,100),('e2',100,1e3),('e3',1e3,1e4),('e4',1e4,1e5),('e5',1e5,1e6),('e6',1e6,1e7),('e7',1e7,1e8),('e8',1e8,1.0001e9)]
OLD=dict(none=(180,22,16,16,20,70,28,8,8),B4C=(230,25,18,18,22,70,24,8,6),**{'3He':(100,14,10,10,12,45,14,8,6)}); H=dict(none=(1.02,1.05,1.12,1.15,1.25,1.05,.6,2.36,3.1),B4C=(.69,.81,1.3,1.76,1.78,1.55,.83,2.39,3.4),**{'3He':(1.63,1.64,1.94,2.41,2.92,2.58,1.43,2.56,3.05)})
from ntof_calorimetry import scint_cal as sc
AW=dict(A=29.,B=37.,C=40.,D=40.); G='DBAC'; rng=np.random.default_rng(1); out=[]
for s,per in(('none','none'),('B4C','pre'),('3He','pre')):
    x=np.load(f'../../holistic4/hard/mc_{s}.npz',allow_pickle=True); Z,kind,E0,w=x['Z'],x['kind'],x['E0'],x['w']; ms=x['ms']+72.2985*19.5/np.sqrt(E0)*1e-3*(19.66/19.5-1); ok=(kind!=3)&(ms>1.008)&(ms<20.)
    if s=='none': print({k:x[k].shape for k in x.files})
    n=dict(hard=np.zeros(len(Z)),soft=np.zeros(len(Z)),hearly=np.zeros(len(Z)))
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(ok&(x['arm']==a)&(x['p'][:,b]>.3)); nm=G[a]+str(b+1)
            for r in range(4):
                E=sc.plastic_MeV(sc.smear_mV(x['p'][q,b].astype(float),nm,rng,period=per),nm,period=per)[0]; n['soft'][q]+=((E>1)&(E<1.75))/4; h=((E>3)&(E<7))/4; n['hard'][q]+=h; n['hearly'][q]+=h*(ms[q]<4)
    for i,(d,lo,hi) in enumerate(D):
        k=(E0>=lo)&(E0<hi); out.append(dict(t=s,d=d,jobs=OLD[s][i],h=H[s][i],**{o:(w[k]*n[o][k]).sum() for o in n},**{'v_'+o:(w[k]**2*n[o][k]).sum() for o in n}))
for s,f in(('none','npn'),('B4C','b4n'),('3He','nph')):
    d=pd.read_parquet(f'../../holistic5/chain/dec_{f}.parquet'); 
    if s=='none': print(d.dtypes.to_string())
    d=d[(d.A==28)&d.Z.isin([13,14])]
    E0=d.E0 if 'E0' in d else None
    for wn,(g,lo,hi) in dict(al_b=('p',1,3),al_w=('g',.5,1.2)).items():
        c=sum(((d[f'{g}{i}']>lo)&(d[f'{g}{i}']<hi)).astype(float) for i in range(2 if g=='p' else 4)); 
        for r in out:
            if r['t']==s: 
                lo_,hi_=[(a,b) for n_,a,b in D if n_==r['d']][0]; k=(E0>=lo_)&(E0<hi_); r[wn]=(c*d.w)[k].sum(); r['v_'+wn]=(c*d.w**2)[k].sum()
T=pd.DataFrame(out); T.to_csv('/media/ucla/work/ntof_pass2/holistic10/room10/size_old.csv',index=False); O=['hard','soft','hearly','al_b','al_w']
pd.set_option('display.width',220); print(T.round(1).to_string())
g=T.groupby('t',sort=False); print(pd.DataFrame({**{o:g[o].sum() for o in O},**{'rel_'+o:g['v_'+o].sum()**.5/g[o].sum() for o in O}}).round(3).to_string())
