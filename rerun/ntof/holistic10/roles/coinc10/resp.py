"""resp.py <3he|none> -- response table of the photon library: per point and photon energy bin (.25 MeV, .5-11): chance of a tag (3-7 MeV pulse) per arm, mean number of partner pulses per arm and energy bin (plastic bars, wall groups), and both by one photon -> resp_<tg>.npz"""
import sys,glob,re,numpy as np,pandas as pd,uproot; from ntof_calorimetry import scint_cal as sc; from coin import EB,WB
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'; PE=np.arange(.5,11.01,.25); NJ=len(PE)-1; NK=len(EB)-1+len(WB)-1; ARM='DBAC'; OPPS={0:1,1:0,2:3,3:2}
def pulses(x,per,r):
    """smeared energies of the 2 bars and 4 wall groups of every cluster"""
    p=np.zeros((len(x['arm']),2)); g=np.zeros((len(x['arm']),4))
    for a in range(4):
        m=np.flatnonzero(x['arm']==a)
        for b in(0,1):
            e=x['p'][m,b].astype(float); k=e>.15; n=ARM[a]+str(b+1); p[m[k],b]=sc.plastic_MeV(sc.smear_mV(e[k],n,r,period=per),n,period=per)[0]
        for h in range(4): e=x['g'][m,h].astype(float); k=e>.05; n=ARM[a]+str(h+1); g[m[k],h]=sc.wall_MeV(sc.smear_wall_mV(e[k],n,r),n)[0]
    return p,g
def kbins(p,g):
    """rows (cluster, kind-energy bin) of all pulses"""
    o=[]
    for b in(0,1): k=np.digitize(p[:,b],EB)-1; m=(k>=0)&(k<len(EB)-1); o.append(np.c_[np.flatnonzero(m),k[m]])
    for h in range(4): k=np.digitize(g[:,h],WB)-1; m=(k>=0)&(k<len(WB)-1); o.append(np.c_[np.flatnonzero(m),k[m]+len(EB)-1])
    return np.concatenate(o)
def selfpairs(x,p,g,w):
    """tags with partner pulses in another arm of the same event: rows (tag cluster, partner cluster, bin)"""
    K=kbins(p,g); ev=x['ev']; T=[np.flatnonzero((p[:,b]>3)&(p[:,b]<7)) for b in(0,1)]; T=np.concatenate(T); o=np.argsort(ev[K[:,0]],kind='stable'); K=K[o]; ke=ev[K[:,0]]; a=np.searchsorted(ke,ev[T]); b=np.searchsorted(ke,ev[T],'right'); n=b-a; i=np.repeat(np.arange(len(T)),n); j=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+np.repeat(a,n); t=T[i]; c=K[j,0]; m=(x['arm'][t]!=x['arm'][c])&(np.abs(x['t'][t]-x['t'][c])<40); return T,t[m],c[m],K[j[m],1]
if __name__=='__main__':
    tg=sys.argv[1]; per={'3he':'pre','none':'none'}[tg]; P=pd.read_parquet(f'points_{tg}.parquet'); n=len(P); r=np.random.default_rng(3); NR=4; TT=np.zeros((2,n,NJ,4)); PP=np.zeros((2,n,NJ,4,NK)); SS=np.zeros((n,NJ,2,NK)); N0=np.zeros((n,NJ)); nt=0
    F=[f for f in sorted(glob.glob(B+f'l_{tg}_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]
    for f in F:
        sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(['ev','arm','t','p','g'],library='np'); q=np.load(B+f'src_{tg}_{sd}.npz'); J=np.clip(((q['E']-.5)/.25).astype(int),0,NJ-1); pt=q['pt'].astype(int); N0+=np.bincount(pt*NJ+J,minlength=n*NJ).reshape(n,NJ); e=x['ev']; h=((e.astype(np.int64)*2654435761)>>9)&1
        for _ in range(NR):
            p,g=pulses(x,per,r); K=kbins(p,g); c=K[:,0]; np.add.at(PP,(h[c],pt[e[c]],J[e[c]],x['arm'][c],K[:,1]),q['w'][e[c]]/NR); T,t,c,k=selfpairs(x,p,g,q['w']); np.add.at(TT,(h[T],pt[e[T]],J[e[T]],x['arm'][T]),q['w'][e[T]]/NR); rel=np.array([OPPS[a] for a in x['arm'][t]])==x['arm'][c]; np.add.at(SS,(pt[e[t]],J[e[t]],rel.astype(int),k),q['w'][e[t]]/NR); nt+=len(T)
    N=np.maximum(N0,1); print(tg,len(F),'runs, photons',N0.sum(),'tags',nt/NR,'photons per point and bin',np.median(N0)); np.savez(f'resp_{tg}.npz',T=TT/(N[None,:,:,None]/2),P=PP/(N[None,:,:,None,None]/2),S=SS/N[:,:,None,None])
