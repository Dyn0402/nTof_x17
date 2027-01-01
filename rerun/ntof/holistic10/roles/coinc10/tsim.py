"""tsim.py -- partners of off-capsule and on-capsule TRACKS of A, C in the library: tag = cluster of arm A or C with a track (|tan| < .5), > 40 mm from the capsule line, plastic > edge and wall > edge; partners as in resp.py -> tsim.csv"""
import glob,re; from resp import *; from model import spec; from coin import EB,WB; import lev
from ntof_calorimetry import scint_cal as sc
GAP={2:27.7,3:29.1}; P=pd.read_parquet('points_3he.parquet'); n=len(P); q_=np.load('resp_3he.npz'); PP=q_['P'].mean(0); r=np.random.default_rng(6); F=[f for f in sorted(glob.glob(B+'l_3he_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; N0=np.zeros((n,NJ)); TO=np.zeros((2,n,NJ,4)); SO=np.zeros((2,n,NJ,2,NK)); raw=np.zeros(2)
for f in F:
    sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(['ev','arm','t','p','g','ntr','u','v','tu','tv'],library='np'); q=np.load(B+f'src_3he_{sd}.npz'); J=np.clip(((q['E']-.5)/.25).astype(int),0,NJ-1); pt=q['pt'].astype(int); N0+=np.bincount(pt*NJ+J,minlength=n*NJ).reshape(n,NJ); e=x['ev']; p,g=pulses(x,'prod',r); K=kbins(p,g); o=np.argsort(e[K[:,0]],kind='stable'); K=K[o]; ke=e[K[:,0]]
    for i in(2,3):
        a='DBAC'[i]; k=np.flatnonzero((x['arm']==i)&(x['ntr']>0))
        if not len(k): continue
        pr=np.mean([np.asarray(sc.triggers(x['p'][k].astype(float),x['g'][k].astype(float),a,r,period='prod')[0]) for _ in range(10)],0); px=x['u'][k]+x['tu'][k]*GAP[i]-239.6*x['tu'][k]; off=(np.abs(px-np.median(px))>40).astype(int) if 0 else (np.abs(px)>40).astype(int); m=pr>0; k,pr,off=k[m],pr[m],off[m]; np.add.at(raw,off,pr)
        np.add.at(TO,(off,pt[e[k]],J[e[k]],i),q['w'][e[k]]*pr); lo=np.searchsorted(ke,e[k]); hi=np.searchsorted(ke,e[k],'right')
        for t in range(len(k)):
            for c,b in K[lo[t]:hi[t]]:
                if x['arm'][c]!=i: SO[off[t],pt[e[k[t]]],J[e[k[t]]],int(OPPS[i]==x['arm'][c]),b]+=q['w'][e[k[t]]]*pr[t]
N=np.maximum(N0,1); TO/=N[None,:,:,None]; SO/=N[None,:,:,None,None]; print('track tags on/off',raw); from cmpa import M9,SUM,v9; from model import REL
PR=np.einsum('pjbk,abr->pjark',PP,REL); cl=P.cl.to_numpy(); w=P.w.to_numpy(); O=[]
def run(nm,zs,sel,o):
    n_=0;b=0;s=0; L=[]
    for i in np.flatnonzero(sel):
        c1,c2=spec(zs(i)); t=TO[o,i]; a=w[i]*(t.sum(1)@c1); A=w[i]*np.einsum('ja,jk,kark->rk' if 0 else 'ja,jl,larc->rc',t,c2,PR[i]); S_=w[i]*np.einsum('jrc,j->rc',SO[o,i],c1); L.append((a,A,S_))
    a=np.array([x[0] for x in L]); A=np.array([x[1] for x in L]); S_=np.array([x[2] for x in L]); g=np.random.default_rng(1); i=g.integers(0,len(a),(200,len(a))); y=lambda Y:M9@v9(Y.sum(0)/a.sum()); bt=np.array([M9@v9((A+S_)[k].sum(0)/max(a[k].sum(),1e-30)) for k in i]); O.append(dict(src=nm,off=o,tracks=a.sum(),**{k:'%.2f+-%.2f (one photon %.2f)'%(100*u,100*v,100*z) for k,u,v,z in zip(SUM,y(A+S_),bt.std(0),y(S_))}))
Z=P.Z.to_numpy()
for o in(1,0): run('own mix near+mid',lambda i:int(Z[i]),np.isin(cl,['near','mid']),o)
for nm,z in(('6 MeV photon',('1',6.1)),('7 MeV photon',('1',7.1)),('8 MeV photon',('1',8.1)),('9 MeV photon',('1',9.1)),('Na',11),('Al',13),('Si',14),('S',16),('Cl',17),('K',19),('Ca',20),('Ti',22),('Cr',24),('Mn',25),('Fe',26),('Ni',28),('Cu',29)):
    for c_ in('near','mid','shell'): run(nm+' '+c_,lambda i:z,cl==c_,1)
O=pd.DataFrame(O); O.to_csv('tsim.csv',index=False); print(O.to_string())
