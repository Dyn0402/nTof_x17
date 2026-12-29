"""t1a.py -- T1 analysis: P(any wall activity above x | plastic 3-9 MeV, >=45 ms), accidentals from the shifted windows, against Geant4 classes. -> t1a.csv"""
import numpy as np,pandas as pd,scint_cal as SC
d=pd.concat([pd.read_parquet(f't1_{i}.parquet') for i in(0,1)]); d=d[(d.t>=45)&(d.t<78)&(d.E>=3)&(d.E<9)&(d.E>=d.Eo)].reset_index(drop=True)
A=d.arm.to_numpy(); ed=np.array([[SC.edge(f'W{a}{g+1}') for g in range(4)] for a in 'ABCD']); k=np.array([[SC.wall_mV(1.,f'{a}{g+1}') for g in range(4)] for a in 'ABCD'])
print('edges mV\n',ed.round(1),'\nmV/MeV\n',k.round(1),'\nedge MeV\n',(ed/k).round(3))
S={}   # per shift: rel = max over groups of sum/edge ; both-ends and any-end
for i in range(7):
    m=np.stack([d[f'm{e}_{i}'].to_numpy() for e in range(1,9)],1).reshape(-1,4,2); s=m.sum(2)/ed[A]; both=(m>0).all(2); S[i]=((s*both).max(1),s.max(1),(m>0).any((1,2)))
def P(fn,sel): 
    x=fn(S[0])[sel].mean(); a=np.mean([fn(S[i])[sel].mean() for i in range(1,7)]); return (x-a)/(1-a),a,(x*(1-x)/sel.sum())**.5
R=[]
for arm in(-1,0,1,2,3):
    sel=np.ones(len(d),bool) if arm<0 else A==arm; o=dict(arm='all' if arm<0 else 'ABCD'[arm],n=sel.sum())
    for nm,fn in dict(both_edge=lambda s:s[0]>1,both_half=lambda s:s[0]>.5,both_q=lambda s:s[0]>.25,both_any=lambda s:s[0]>0,any_edge=lambda s:s[1]>1,any_half=lambda s:s[1]>.5,any_any=lambda s:s[2]).items(): p,a,e=P(fn,sel); o[nm]=round(p,4); o['acc_'+nm]=round(a,4)
    o['e']=e; R.append(o)
R=pd.DataFrame(R); print(R.to_string())
r=[]
CG=dict(plastic=9062.2,liquid=19611,lsvessel=7498.9,wall=2265.6,chamber=615.8); T=dict(caps='c0n',plastic='pl0n',liquid='liq0n',lsvessel='ves0n',wall='wall0n',chamber='cham0n')
for c,t in T.items():
    x=pd.read_parquet(f'/media/ucla/work/ntof_pass2/holistic3/second/wall/sim/{t}_arms.parquet'); rng=np.random.default_rng(1); N=pd.read_csv(f'/media/ucla/work/ntof_pass2/holistic3/second/wall/sim/{t}_skim.csv').events[0]
    for i,l in enumerate('DBAC'):
        q=x[x.arm==i]; E=np.stack([SC.plastic_MeV(SC.smear_mV(q[k_].to_numpy(),f'{l}{j+1}',rng),f'{l}{j+1}')[0] for j,k_ in enumerate(('pL','pR'))],1).max(1); m=(E>=3)&(E<9); g=q[['g0','g1','g2','g3']].to_numpy()[m]; sm=np.stack([SC.smear_wall_mV(g[:,j],f'{l}{j+1}',rng)/SC.edge(f'W{l}{j+1}') for j in range(4)],1).max(1); r.append(dict(cls=c,arm=l,n=m.sum(),perN=m.sum()/N,edge=(sm>1).mean(),half=(sm>.5).mean(),q=(sm>.25).mean(),any=(g.max(1)>1e-3).mean(),any_bar=(q[[f'b{b}' for b in range(20)]].to_numpy()[m].max(1)>1e-3).mean()))
r=pd.DataFrame(r); r.to_csv('t1_sim.csv',index=False); print(r.round(3).to_string()); R.to_csv('t1a.csv',index=False)
