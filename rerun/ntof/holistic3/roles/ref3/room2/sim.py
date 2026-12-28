"""sim.py -- room's Geant4 clusters, own reader and own weights. One row per bar pulse. -> sim_<set>.npz (e,arm,bar,t,w,kind,Z,A,E0,job)"""
import numpy as np,uproot,glob,os,sys; from collections import defaultdict
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); F=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2']; v,e=F.to_numpy(); n=v*np.log(e[1:]/e[:-1]); c=np.sqrt(e[1:]*e[:-1]); n=n*np.where(c<=.1,.96,.98); C=np.r_[0,np.cumsum(n)]
N=lambda a,b:np.interp(np.log(b),np.log(e),C)-np.interp(np.log(a),np.log(e),C)
R='../../room/'
for s,d,sub in (('jn','july','july'),('b4h','var2','var2'),('w20','wrap','wrap'),('he','main','main'),('cov','var2','var2')):
    J=[l.split() for l in open(f'{R}condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s]; ok=[f for f in J if os.path.exists(f'{R}eos/{d}/{f[0]}_clu.root')]; tot=defaultdict(int)
    for f in ok: tot[f[3],f[4]]+=int(f[1])
    O=defaultdict(list)
    for f in ok:
        a=uproot.open(f'{R}eos/{d}/{f[0]}_clu.root')['clu'].arrays(['p','arm','t','kind','Z','A','E0'],library='np'); w=N(float(f[3]),float(f[4]))/tot[f[3],f[4]]
        for b in (0,1):
            m=a['p'][:,b]>.4; O['e'].append(a['p'][m,b]); O['w'].append(np.full(m.sum(),w)); O['bar'].append(np.full(m.sum(),b))
            for k in ('arm','t','kind','Z','A','E0'): O[k].append(a[k][m])
    np.savez(f'sim_{s}.npz',**{k:np.concatenate(v) for k,v in O.items()}); print(s,len(ok),'of',len(J),{k:(q,round(N(float(k[0]),float(k[1])))) for k,q in tot.items()})
    x={k:np.concatenate(v) for k,v in O.items()}; es=x['e']*(1+.06*np.random.default_rng(0).standard_normal(len(x['e']))/np.sqrt(np.maximum(x['e'],.05))); q=(x['t']>1.0079e6)&(x['t']<20.277e6)&(x['kind']!=3)
    for a in (None,2,1,3,0): m=q&((x['arm']==a) if a is not None else True); print('   arm',{None:'all',0:'D',1:'B',2:'A',3:'C'}[a],'soft %.0f +- %.0f hard %.0f +- %.0f'%tuple(z for lo,hi in ((1,1.75),(3,7)) for z in (x['w'][m&(es>lo)&(es<hi)].sum(),np.sqrt((x['w'][m&(es>lo)&(es<hi)]**2).sum()))))
