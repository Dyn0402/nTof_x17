"""mycube.py -- own Geant4 cube [target][H, Al, other][direct, wandered][time][energy .5 MeV], tube resolution, xs weights on (w) and off (u) -> mycube.npz"""
import numpy as np,sys,os
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/response'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/response'); import resp as RP; os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard'); sys.path.insert(0,'.'); from lib import LU
Z0=np.load('/media/ucla/work/ntof_pass2/holistic5/direct/cube2.npz'); T=Z0['T']; E=np.arange(1,7.01,.5); K=dict(none=(.84,.81),B4C=(.83,.81),**{'3He':(.97,.96)}); O={}; r=np.random.default_rng(11)
for s in('none','B4C','3He','E_none','E_3He','E_nopb'):
    x=np.load(f'mc_{s}.npz'); k=x['kind']; c=np.where((x['Z']==1)&(k!=2),0,np.where((x['Z']==13),1,2)); tof=72.2985*19.5/np.sqrt(x['E0'])*1e-3; dl=x['ms']-tof; ms=x['ms']+tof*(19.66/19.5-1); o=np.zeros((2,2,3,2,9,12))
    for i,b in enumerate(('A1','A2','B1','B2','C1','C2','D1','D2')):
        p=x['p'][:,int(b[1])-1]; q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(p>1e-3)&(k!=3)&(ms>T[0])&(ms<T[-1])); a_,b_=RP.ab(b); e=p[q]; 
        lu=np.where(k[q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.); f=1. if s[0]=='E' else np.where(c[q]==0,K[s][0],K[s][1])
        for _ in range(6):
            y=e+r.standard_normal(len(e))*np.sqrt(a_**2*e+(b_*e)**2)
            for v,w in enumerate((x['w'][q]*lu*f,x['w'][q]*f)):
                for n in(0,1): h=np.histogramdd(np.c_[c[q],(dl[q]>1).astype(int),ms[q],y],[[-.5,.5,1.5,2.5],[-.5,.5,1.5],T,E],weights=w**(n+1))[0]; o[v,n]+=h/6
    O[s]=o
np.savez('/media/ucla/work/ntof_pass2/holistic5/ref5b/mycube.npz',T=T,E=E,**O)
for s in('none','B4C','3He'):
    g=O[s][0,0]; d=Z0['G_'+s][:,0]; print(s,'low H/Al/oth, dir:',g[:,0,:,:3].sum((1,2)).round(),'wand',g[:,1,:,:3].sum((1,2)).round(),'| hard dir',g[:,0,:,4:].sum((1,2)).round(),'wand',g[:,1,:,4:].sum((1,2)).round(),'| direct: H low',d[0][...,:6].sum((1,2)).round(),'nonH hard',d[1][...,8:24].sum((1,2)).round())
