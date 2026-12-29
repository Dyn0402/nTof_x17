"""cos.py -- beam-off plastic pulses per live second, per arm, energy band (spec's response), with / without a wall pulse (+-40 ns) -> cos.npy [arm, wall/no, band] in counts per s"""
import glob,numpy as np,pandas as pd,uproot,scint_cal as SC
RS=pd.read_csv('nr/resp.csv').set_index('bar'); g=np.linspace(0,60,12001); BE=np.array([3,3.6,4.4,5.5,7,9,14.]); MV=.0306
f=lambda p:np.where(g<p.L0,p.k*g,p.k*(p.L0+(g-p.L0)/(1+p.c*np.maximum(g-p.L0,0)))); iE=lambda m,b:np.interp(m,f(RS.loc[b]),g)/SC.LE; H=np.zeros((4,2,6)); nb=0
def near(ks,mv,x,W):
    lo=np.searchsorted(ks,x-W); hi=np.searchsorted(ks,x+W); o=np.zeros(len(x))
    for n in range(4): ok=lo+n<hi; j=np.minimum(lo+n,len(ks)-1); b=ok&(mv[j]>o); o[b]=mv[j][b]
    return o
for F in sorted(glob.glob('/media/dylan/data/x17/beam_july/ntof_data/run*.parts/*.root')):
    u=uproot.open(F); B=set()
    for a in range(4):
        A='ABCD'[a]; T={}
        for d in('WAL','PSS'):
            x=u[d+A].arrays(['BunchNumber','detn','tof','amp'],library='np'); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k); B|=set(np.unique(x['BunchNumber']))
            for n in np.unique(x['detn']): m=x['detn'][o]==n; T[d,int(n)]=(k[o][m],x['amp'][o][m]*MV)
        for b in(1,2):
            ks,mv=T['PSS',b]; E=iE(mv,f'{A}{b}'); eo=iE(near(*T['PSS',3-b],ks,40),f'{A}{3-b}'); s=(E>=3)&(E<14)&(E>=eo); ks,E=ks[s],E[s]; w=np.stack([(lambda p,q:np.where((p>0)&(q>0),p+q,0)/SC.edge(f'W{A}{i+1}'))(near(*T['WAL',2*i+1],ks+5,45),near(*T['WAL',2*i+2],ks+5,45)) for i in range(4)],1).max(1)>1; H[a,0]+=np.histogram(E[w],BE)[0]; H[a,1]+=np.histogram(E[~w],BE)[0]
    nb+=len(B)
print('windows (file-wise bunches)',nb,'live s with 35355 windows',35355*.0785); H/=35355*.0785; np.save('cos.npy',H); print(H.round(3)); print('P',(H[:,0].sum(0)/H.sum((0,1))).round(3),'per s 3-9',H[:,:,:5].sum())
w=pd.concat([pd.read_parquet(f'nr/wide_{i}.parquet',filters=[('t','>=',42),('t','<',79)]) for i in(0,1)]); w=w[(w.E>=w.Eo)]; Y=np.stack([np.stack([np.histogram(w.E[(w.arm==a)&((w.x>1)==(k==0))],BE)[0] for k in(0,1)]) for a in range(4)]).astype(float); np.save('late_raw.npy',Y)
import glob as G; nbu=sum(len(pd.read_parquet(x)) for x in G.glob('/media/ucla/work/ntof_pass2/holistic/trigger/pulses/*.bunches.parquet')); C=H*nbu*.037; print('bunches',nbu,'cosmic share of late raw by band',(C.sum((0,1))/Y.sum((0,1))).round(3)); N=Y-C; print('P raw',(Y[:,0].sum(0)/Y.sum((0,1))).round(3),'P after cosmics',(N[:,0].sum(0)/N.sum((0,1))).round(3)); print('3-9: raw',Y[:,0,:5].sum()/Y[:,:,:5].sum(),'net',N[:,0,:5].sum()/N[:,:,:5].sum(),'per arm',(N[:,0,:5].sum(1)/N[:,:,:5].sum((1,2))).round(3)); np.save('late_net.npy',N)
