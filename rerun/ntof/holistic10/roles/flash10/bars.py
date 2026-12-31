"""bars.py -- plastic pulses of 1-8 MeV per 7e12 p, sum of 8 bars / 4 = per arm, against time: data (histograms of ref3) and Geant4 with the room (existing campaign, all neutron energies, no edge source). -> bars.csv"""
import sys,os,numpy as np,pandas as pd,uproot; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic3/room']; R='/media/ucla/work/ntof_pass2/holistic3/room/'
from ntof_calorimetry import scint_cal as sc
import ana
T=np.array([.1,.2,.4,.7,1.,2,3.2,5,8,12,16,20,30,50,79.]); D={}
for tg,r in(('none',224345),('b4c',224450),('he',224457),('he_prod',224570)):
    z=np.load(f'../../holistic3/ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']; v=np.zeros((3,len(T)-1))
    for a in 'ABCD':
        for b in '12':
            q=float(z['Q_'+a]); H=np.c_[np.zeros(300),np.cumsum(z['H_'+a+b],1)]
            for j,(lo,hi) in enumerate(((1,8),(1,1.75),(3,8))):
                l,h=[float(np.ravel(sc.plastic_mV(E,a+b,run=r))[0]) for E in(lo,hi)]; n=np.array([np.interp(h,AE,x)-np.interp(l,AE,x) for x in H]); c=np.r_[0,np.cumsum(n)]; v[j]+=np.diff(np.interp(np.log(T),np.log(TE),c))/q/4
    D[tg]=v
S={}; rng=np.random.default_rng(1)
for tg,(d,sub,pre) in dict(none=('eos/nplate','condor/nplate.sub','npn_'),he=('eos/nplate','condor/nplate.sub','nph_'),b4c=('eos/b4n','condor/b4n.sub','b4n_')).items():
    J={t:j for t,j in ana.jobs([R+sub]).items() if t.startswith(pre) and os.path.exists(f'{R}{d}/{t}_clu.root')}; n={}
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    v=np.zeros((3,len(T)-1)); v2=v.copy(); hi=np.zeros(len(T)-1)
    for t,j in J.items():
        a=uproot.open(f'{R}{d}/{t}_clu.root')['clu'].arrays(['p','t'],library='np'); w=ana.npulse(j['lo'],j['hi'])/n[j['lo']]
        for b in(0,1):
            e=a['p'][:,b]; e=e*(1+.06*rng.standard_normal(len(e))/np.sqrt(np.maximum(e,.05)))
            for k,(lo,h_) in enumerate(((1,8),(1,1.75),(3,8))): m=(e>lo)&(e<h_); h=np.histogram(a['t'][m]/1e6,T)[0]; v[k]+=w*h/4; v2[k]+=w*w*h/16; hi+=(w*h/4 if k==0 and j['lo']>=1e3 else 0)
    S[tg]=(v,np.sqrt(v2),hi)
o=[]
for tg in D:
    s=S['he' if tg=='he_prod' else tg]
    for i in range(len(T)-1): o.append(dict(target=tg,t0=T[i],t1=T[i+1],data=D[tg][0][i],soft=D[tg][1][i],hard=D[tg][2][i],g4=s[0][0][i],e_g4=s[1][0][i],g4soft=s[0][1][i],g4hard=s[0][2][i],g4_gt1keV=s[2][i]))
O=pd.DataFrame(o); O['r']=O.data/O.g4; O.to_csv('bars.csv',index=False); pd.set_option('display.width',200); print(O.round(2).to_string()); print(O[O.t0>=1].groupby('target')[['data','g4']].sum())
