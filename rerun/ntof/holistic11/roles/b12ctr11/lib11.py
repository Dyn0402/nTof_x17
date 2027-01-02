"""lib11.py -- data and simulated classes for b12ctr11"""
import numpy as np,pandas as pd,json,os; from ntof_calorimetry import scint_cal as sc
TAU=29.14; BARS=['A1','A2','B1','B2','C1','C2','D1','D2']; BANDS=[(3,5),(5,8),(8,13)]; WT=.15
COS=[224678,224679,224680,224681,224682,224683,224684,224685,224686]; SETS=dict(none=[224345,224347,224349,224353],B4C=[224452,224453],pre=[224457],prod=[224570,224600])
def load(rs):
    D=[];Q=0;nb=0;ded=0
    for r in rs:
        if not os.path.exists(f'run/q_{r}.json'): continue
        j=json.load(open(f'run/q_{r}.json')); d=pd.read_parquet(f'run/q_{r}.parquet'); d['run']=r; D.append(d); Q+=j['Q']; nb+=j['nb']; ded+=j['ded']
    return pd.concat(D,ignore_index=True),Q,nb,ded
def cosm():
    """beam-off pulses 5-80 ms and the live seconds"""
    d,_,nb,_=load(COS); d=d[(d.t>5)&(d.t<79.9)]; return d,nb*.0749
ex=lambda a,b,T=TAU:np.exp(-np.asarray(a)/T)-np.exp(-np.asarray(b)/T)
S3='/media/ucla/work/ntof_pass2/holistic3/second/wall/sim/'; S4='/media/ucla/work/ntof_pass2/holistic4/pwall/sim/'
TG=dict(caps=['c0n','c1n'],plastic=['pl0n'],liquid=['liq0n'],lsvessel=['ves0n'],wall=['wall0n'],chamber=['cham0n'],behind=['behind'],guide=['guide'],holder=['holder']); LET='DBAC'   # Geant4 arm 0..3
CARB=dict(plastic=9062.,liquid=19611.,lsvessel=7499.,wall=2266.,chamber=616.)
OPS={0:1,1:0,2:3,3:2}
def sim(c,per='prod',nr=5,seed=2):
    """simulated plastic pulses > 2 MeV of class c: frame with bar (0-7 as data), E, gE (own wall), oE, popp, pnb, liq; weight 1/nr; N decays"""
    N=0;L=[]; r=np.random.default_rng(seed)
    for i,t in enumerate(TG[c]):
        if t in('behind','guide','holder'): d=pd.read_parquet(S4+t+'_arms.parquet'); N+=int(open(S4+t+'_n.txt').read())
        else: d=pd.read_parquet(S3+t+'_arms.parquet'); N+=int(pd.read_csv(S3+t+'_skim.csv').events[0])
        d['event']=d.event+10**8*i; L.append(d)
    d=pd.concat(L,ignore_index=True); O=[]; arm=d.arm.to_numpy(int); n=len(d)
    for q in range(nr):
        p=np.zeros((n,2)); g=np.zeros((n,4))
        for a in range(4):
            m=np.flatnonzero(arm==a); l=LET[a]
            for b,k in enumerate(('pL','pR')): p[m,b]=sc.plastic_MeV(sc.smear_mV(d[k].to_numpy(float)[m],f'{l}{b+1}',r,period=per),f'{l}{b+1}',period=per)[0]
            for h in range(4): g[m,h]=sc.wall_MeV(sc.smear_wall_mV(d[f'g{h}'].to_numpy(float)[m],f'{l}{h+1}',r),f'{l}{h+1}')[0]
        gm=g.max(1); e=d.event.to_numpy(); M=pd.DataFrame(dict(ev=e,arm=arm,p=p.max(1),g=gm)); x=M.pivot(index='ev',columns='arm',values='p').reindex(columns=range(4)).fillna(0); y=M.pivot(index='ev',columns='arm',values='g').reindex(columns=range(4)).fillna(0); ix=x.index.get_indexer(e); X,Y=x.to_numpy()[ix],y.to_numpy()[ix]
        op=np.array([OPS[a] for a in arm]); R=np.arange(n); nb=np.array([[h for h in range(4) if h not in(a,OPS[a])] for a in arm])
        for b in(0,1):
            m=p[:,b]>2; O.append(pd.DataFrame(dict(bar=np.array([2*'ABCD'.index(LET[a])+b for a in arm])[m],E=p[m,b],gE=gm[m],oE=p[m,1-b],pop=X[R,op][m],wop=Y[R,op][m],pn0=X[R,nb[:,0]][m],wn0=Y[R,nb[:,0]][m],pn1=X[R,nb[:,1]][m],wn1=Y[R,nb[:,1]][m],liq=d.liq.to_numpy(float)[m],w=1/nr)))
    return pd.concat(O,ignore_index=True),N
