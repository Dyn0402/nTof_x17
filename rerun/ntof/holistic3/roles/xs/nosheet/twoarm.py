"""twoarm.py -- share of 12B from outside from events in opposite arms (data: calo, holistic/calo/pairs3.py: rate per own trigger). Simulated opposite pairs per own trigger for each class, with (geant's tables) and without the sheet (my runs). Second arm above 0.9 x edges. -> twoarm.csv"""
import numpy as np,pandas as pd,glob; from ntof_calorimetry import scint_cal as S; H='/media/ucla/work/ntof_pass2/holistic3/xs/'; GT='/media/ucla/work/ntof_pass2/holistic2/geant/tables/'; L={0:'D',1:'B',2:'A',3:'C'}; O=[]
def frac(t):
    F={}; 
    for a,l in L.items():
        x=t[t.arm==a]; r=np.random.default_rng(3+a); p=np.stack([S.smear_mV(x[c].to_numpy(float),f'{l}{i+1}',r)/S.edge(f'{l}{i+1}') for i,c in enumerate(('pL','pR'))],1).max(1); w=np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{l}{i+1}',r)/S.edge(f'W{l}{i+1}') for i in range(4)],1).max(1); F[a]=pd.DataFrame(dict(ev=x.event.to_numpy(),own=(p>=1)&(w>=1),lo=(p>=.9)&(w>=.9)))
    n=sum(f.own.sum() for f in F.values()); opp=adj=0
    for a in range(4):
        for b in range(a+1,4): m=F[a].merge(F[b],on='ev'); k=((m.own_x&m.lo_y)|(m.own_y&m.lo_x)).sum(); opp,adj=(opp+k,adj) if {a,b} in({0,1},{2,3}) else (opp,adj+k)
    return n,opp,adj
C=['event','arm','g0','g1','g2','g3','pL','pR']
for k in('caps','plastic','wall','chamber','liquid','lsvessel'):
    ws=frac(pd.read_parquet(GT+f'arms_{k}.parquet',columns=C)); fs=sorted(glob.glob(H+f"nosheet/sim/{'drawn' if k=='caps' else k}_[0-9]_arms.parquet")); ns=np.sum([frac(pd.read_parquet(f,columns=C)) for f in fs],0)
    for g,v in(('with',ws),('without',ns)): O.append(dict(cls=k,sheet=g,own=v[0],opp_pct=100*v[1]/v[0],e=100*max(v[1],1)**.5/v[0],adj_pct=100*v[2]/v[0]))
O=pd.DataFrame(O); O.to_csv(H+'nosheet/twoarm.csv',index=False); print(O.round(3).to_string())
