"""early.py -- effect of the new plastic response on the early singles (1-20 ms) per target: data (ref3's histograms and gains, 12B removed as room/base.py) and Geant4 (room's clusters without the sheet, read through hard/mc_*.npz), old table / new curve / new curve + width. Saturation is taken at fixed mV. -> early.csv"""
import sys; sys.argv=['x']; import os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); import lib as HL; from lib import GN,LU,RUN,F as FT,ex,L0,L1,H3,BARS,P,smear,mv
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/spec'); import numpy as np,pandas as pd; import rfit as RF
K=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/spec/resp_2_K.csv').set_index('bar'); EB=np.array([1,1.75,3,4,5,6,7,8.]); T0,T1=1.0079,19.95; fl=ex(T0,T1)/ex(L0,L1)
f=dict(old=lambda L,b,g:mv(L*g,P.k[b],P.c[b]),new=lambda L,b,g:RF.f(L*g,(K.k[b],K.c[b],K.L0[b]),'K')); O=[]
def cnt(per,b,md,t0,t1):
    n=0.;q=0.
    for r in RUN[per]: z=np.load(H3+f'ref3/room2/r_{r}.npz'); u,v=np.searchsorted(z['TE'],[t0,t1]); n=n+np.diff(np.interp(f[md](EB,b,GN[per,b]),z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))])); q+=float(z['Q_'+b[0]])
    return n/q
for per in('none','B4C','3He'):
    x=dict(np.load(f'/media/ucla/work/ntof_pass2/holistic4/hard/mc_{per}.npz')); rng=np.random.default_rng(1)
    for b in BARS:
        r={md:cnt(per,b,md,T0,T1)-FT[per]*fl*cnt('prod',b,md,L0,L1) for md in f}; q=(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>T0)&(x['ms']<T1); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.); m={}
        for wd,a,c in(('old',P.a[b],P.b[b]),('new',K.a[b],K.b[b])): m[wd]=sum(np.histogram(smear(e,rng.normal(size=len(e)),a,c),EB,weights=w)[0] for _ in range(8))/8
        for i in range(len(EB)-1): O.append(dict(per=per,bar=b,lo=EB[i],hi=EB[i+1],d_old=r['old'][i],d_new=r['new'][i],m_old=m['old'][i],m_new=m['new'][i]))
O=pd.DataFrame(O); O.to_csv('early.csv',index=False); g=O.groupby(['per','lo'])[['d_old','d_new','m_old','m_new']].sum(); g['data/G4 old']=g.d_old/g.m_old; g['new curve']=g.d_new/g.m_old; g['new curve+width']=g.d_new/g.m_new; print(g.round(2).to_string()); h=O[O.lo.between(3,6)].groupby('per')[['d_old','d_new','m_old','m_new']].sum(); h['old']=h.d_old/h.m_old; h['new']=h.d_new/h.m_new; print(h.round(2)); s=O[(O.lo.between(3,6))&O.bar.isin(['A1','A2','B2'])].groupby('per')[['d_old','d_new','m_old','m_new']].sum(); print('A1 A2 B2',(s.d_old/s.m_old).round(2).to_dict(),(s.d_new/s.m_new).round(2).to_dict())
