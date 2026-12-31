import glob,uproot,numpy as np,pandas as pd,re,sys
H='/media/ucla/work/ntof_pass2/'; exec(open(H+'holistic10/refroom10/m4.py').read().split("D={(l,s)")[0]); G='DBAC'
def cnt(x,wt,cl,seed=1,NR=12):
    r=np.random.default_rng(seed); t=x['t']/1e6; win=(t>1.008)&(t<20)&(x['kind']!=3); o=np.zeros((2,3)); v=np.zeros(2)
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(win&(x['arm']==a)&(x['p'][:,b]>.5)); e=x['p'][q,b].astype(float); n=G[a]+str(b+1); i=np.minimum((e*2).astype(int),23); Z=x['Z'][q]; cap=x['kind'][q]==1; W=wt[q]*np.stack([np.ones(len(q)),np.where(cap,L2[Z,i],1.),np.where(cap,L3[Z,i],1.)])
            for _ in range(NR):
                E=sc.plastic_MeV(sc.smear_mV(e,n,r,period='pre'),n,period='pre')[0]
                for k,m in enumerate(((E>3)&(E<7),(E>1)&(E<1.75))): o[k]+=W[:,m].sum(1)/NR; v[k]+=(W[2 if cl else 1,m]**2).sum()/NR
    return o,v**.5
D=H+'holistic10/'; F=[(D+f'room10/out/ohe_th{s}',n) for s,n in(('',300000),('_601',330000),('_602',330000),('_603',330000))]+[(D+'room10/eos/test/old_nph_th_000',1000000)]+[(f[:-9],650000) for f in sorted(glob.glob(D+'refroom10/out/rohe_*_clu.root'))]
X={};N=0
for f,n in F:
    a=uproot.open(f+'_clu.root')['clu'].arrays(['p','arm','t','kind','Z'],library='np'); N+=n; [X.setdefault(k,[]).append(a[k]) for k in a]
X={k:np.concatenate(v) for k,v in X.items()}; n4,e4=cnt(X,np.full(len(X['t']),1e6/N),1); print('files',len(F),'neutrons',N)
o=dict(np.load(C+'old_3He_219.npz')); m=o['lo']==o['lo'].min(); o={k:o[k][m] for k in('p','arm','t','kind','Z')}; n2,e2=cnt(o,np.full(m.sum(),1e6/1e8),0)
fx=pd.read_csv(H+'holistic10/room10/fix112.csv').set_index(['set','q']).ratio
for k,nm,q in((0,'hard','hard 3-7'),(1,'soft','soft 1-1.75')):
    ref=n2[k,1]*fx['3He',q]; print(nm,'per 1e6 n: 11.2.1 w2 x repair %.2f +- %.2f'%(ref,e2[k]*fx['3He',q]),'| 11.4 raw %.2f w2 %.2f w3 %.2f +- %.2f'%(*n4[k],e4[k]),'| ratio w2 %.3f w3 %.3f +- %.3f'%(n4[k,1]/ref,n4[k,2]/ref,e4[k]/ref))
