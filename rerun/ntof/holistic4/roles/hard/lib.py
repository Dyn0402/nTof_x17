"""lib.py -- data and Geant4 plastic singles per 7e12 p in any time/energy bins. Data: ref3 r_*.npz + gains_c. MC: room cluster files, all decades, true info."""
import sys,os,numpy as np,pandas as pd,uproot
from collections import defaultdict
H3='/media/ucla/work/ntof_pass2/holistic3/'; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/escale',H3+'room']
import ll; from ll import mv,inv,smear,BARS; import ana
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); GN=pd.read_csv(H3+'ref3/room2/gains_c.csv').set_index(['per','bar']).H
RUN=dict(none=[224345,224347,224353],B4C=[224450,224452],**{'3He':[224457],'prod':[224570]}); F=dict(none=.154,B4C=.314,**{'3He':.9,'prod':1.})
W=pd.read_csv(H3+'xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); L0,L1=32.,79.
SETS=dict(none=('nplate','nplate','npn'),B4C=('b4n','b4n','b4n'),**{'3He':('nplate','nplate','nph'),'E_none':('mains2','mains2','rn_no_ins'),'E_3He':('mains2','mains2','rn_he_ins'),'E_nopb':('mains2','mains2','rn_no_nopb'),'rg':('mains2','mains2','rg_no_ins'),'bg':('mains2','mains2','bg_no_ins'),'bg_he':('mains2','mains2','bg_he_ins')})
def loadmc(s):
    fn=f'mc_{s}.npz'
    if os.path.exists(fn): return dict(np.load(fn,allow_pickle=True))
    d,sub,pre=SETS[s]; D=H3+f'room/eos/{d}/'; J={t:j for t,j in ana.jobs([H3+f'room/condor/{sub}.sub']).items() if t.startswith(pre+'_') and os.path.exists(D+t+'_clu.root')}; n=defaultdict(int); O=defaultdict(list)
    for j in J.values(): n[j['lo']]+=j['n']
    for i,(t,j) in enumerate(J.items()):
        w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]
        a=uproot.open(D+t+'_clu.root')['clu'].arrays(['ev','p','g','arm','t','kind','Z','A','l','x','y','z','En','E0','ke'],library='np')
        m=(a['p'].max(1)>.4)&(a['t']>2e5)
        for k in a: O[k].append(a[k][m])
        O['w'].append(np.full(m.sum(),w)); O['lo'].append(np.full(m.sum(),j['lo'])); O['job'].append(np.full(m.sum(),i))
    x={k:np.concatenate(v) for k,v in O.items()}; x['ms']=x['t']/1e6; np.savez(fn,**x); print(s,len(J),{k:round(w) for k,w in n.items()}); return x
def bars(x,nrep=4,seed=1):
    """rows (bar pulse): smeared energy E, ms, w (xs weighted /nrep), index of cluster, bar number"""
    rng=np.random.default_rng(seed); R=[]
    for i,b in enumerate(BARS):
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep): R.append(np.c_[smear(e,rng.normal(size=len(e)),P.a[b],P.b[b]),x['ms'][q],w/nrep,q,np.full(len(q),i)])
    return np.concatenate(R)
def cube(per,T,E,sc=1.,sub=True,runs=None,bars_=BARS):
    """data [bar,time,energy] per pulse and variance"""
    T,E=np.asarray(T,float),np.asarray(E,float); N=np.zeros((len(bars_),len(T)-1,len(E)-1)); Q=np.zeros(len(bars_)); ZP=np.load(H3+'ref3/room2/r_224570.npz')
    for r in runs or RUN[per]:
        z=np.load(H3+f'ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']
        for i,b in enumerate(bars_):
            C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.array([np.interp(np.log(T),np.log(TE),C[:,k]) for k in range(400)]).T; h=np.diff(h,axis=0); m=mv(E,GN[per,b]*sc*P.k[b],P.c[b]*GN[per,b]); N[i]+=np.array([np.diff(np.interp(m,AE,np.r_[0,np.cumsum(k)])) for k in h]); Q[i]+=float(z['Q_'+b[0]])
    D=N/Q[:,None,None]; V=(N+.5)/Q[:,None,None]**2
    if sub:
        u,v=np.searchsorted(ZP['TE'],[L0,L1])
        for i,b in enumerate(bars_):
            l=np.diff(np.interp(mv(E,GN['prod',b]*sc*P.k[b],P.c[b]*GN['prod',b]),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v].sum(0))]))/float(ZP['Q_'+b[0]]); D[i]-=F[per]*np.outer([ex(a,c) for a,c in zip(T[:-1],T[1:])],l)/ex(ZP['TE'][u],ZP['TE'][v])
    return D,V
