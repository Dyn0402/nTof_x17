"""unf.py -- describe the early data (singles and pairs in 8 plastic bins, 1.2-8 ms, 3He) with non-negative sums of single gamma lines from 6 places (room's build)"""
import glob,sys,uproot,numpy as np,pandas as pd; from scipy.optimize import nnls
EB=np.array([2,2.5,3,3.6,4.4,5.2,6.4,7.2,8]); WM=np.array([40/125,37/122,29/85,40/120]); rng=np.random.default_rng(1); sm=lambda x:x*(1+.06*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
def res(t):
    a=uproot.open(f'wall/sim/{t}_clu.root')['clu'].arrays(['g','p','arm','ntr'],library='np'); N=int(open(f'wall/sim/{t}_n.txt').read()); p=sm(a['p']).max(1); h=sm(a['g']).max(1)>WM[a['arm']]; return np.histogram(p,EB)[0]/N*1e6,np.histogram(p[h],EB)[0]/N*1e6,np.histogram(p[h&(a['ntr']>0)],EB)[0]/N*1e6
if __name__=='__main__':
    LB={t.split('/')[-1][:-9]:res(t.split('/')[-1][:-9]) for t in sorted(glob.glob('wall/sim/L_*_clu.root'))}; print('P 3-7.2 MeV (rows energy)'); print(pd.DataFrame([dict(place=k[2:].rsplit('_',1)[0],E=k.rsplit('_',1)[1],P=v[1][2:7].sum()/max(v[0][2:7].sum(),1e-9)) for k,v in LB.items()]).pivot(index='E',columns='place',values='P').round(3).to_string())
    d=pd.read_csv('wall/edata.csv'); d=d[(d.arm<0)&(d.t0==1.2)&(d.t1==8)].iloc[:8]; s,p=d.s.to_numpy(),d.p.to_numpy(); lo=2   # fit from 3 MeV
    for nm,es,ep in(('3 % / 8 %',.03,.08),('10 % / 10 %',.10,.10)):
        for f in ('all','7.7+6.1+4.7','cap out'):
            K=[k for k in LB if (f=='all' or (f[0]=='7' and k.rsplit('_',1)[1] in('7.7','6.1','4.7')) or (f=='cap out' and '_cap_' not in k and '_near_' not in k))]; A=np.array([np.r_[LB[k][0][lo:]/(es*s[lo:]),LB[k][1][lo:]/(ep*np.maximum(p[lo:],.3))] for k in K]).T; y=np.r_[1/es*np.ones(8-lo),p[lo:]/(ep*np.maximum(p[lo:],.3))]; x,r=nnls(A,y); mS=sum(a*LB[k][0] for a,k in zip(x,K)); mP=sum(a*LB[k][1] for a,k in zip(x,K)); mT=sum(a*LB[k][2] for a,k in zip(x,K))
            print(nm,f,'chi2',round(r*r,1),'ndf',12,{k[2:]:round(a*LB[k][0][2:7].sum()/s[2:7].sum(),2) for a,k in zip(x,K) if a>0},'singles m/d',(mS/s).round(2),'pairs m/d',(mP/p).round(2),'tracked',round(mT[2:7].sum()/mP[2:7].sum(),2))
