import sys,glob,re,numpy as np; sys.path.insert(0,'.')
import extent as X
def edges(lv):
    def e(S):
        m=np.median(S,0);pl=np.mean(np.sort(m)[-5:]);h=pl*lv;i=np.flatnonzero(m>h);a,b=i[0],i[-1]
        return (a-1+(h-m[a-1])/(m[a]-m[a-1]) if a>0 else 0.),(b+(m[b]-h)/(m[b]-m[b+1]) if b<len(m)-1 else np.nan)
    return e
def load(pat,p):
    o={}
    for f in sorted(glob.glob(pat)):
        z=np.load(f); i,C,S,_=X.prep(z['W'+p],z['noise'+p],z['pos'+p],z['t'+p]); o[float(re.search(r'_([\d.]+)\.npz',f)[1])]=(z['t'+p][i],C,S)
    return o
p=sys.argv[1]
simN,simB=load('wf/simW_D_*.npz',p),load('wf/bsim_D_*.npz',p)
z=np.load('ext_D.npz'); n=tuple(z[f'{p}_{i}'] for i in (0,1,2)); u=z[f'{p}_3']
b=np.load(f'ext_bench_D{p}.npz'); g=(b['cen']>200) if p=='x' else np.ones(len(b['j']),bool); B=(b['j'][g],b['C'][g],b['S'][g])
def rb(sims,lv,jm,D,seed=None):
    X.edges=edges(lv); G=sorted(sims); e=[X.gap(*sims[k],jmax=jm)[0]['ext'] for k in G]; k=np.isfinite(e); c=np.polyfit(np.array(e)[k],np.array(G)[k],1) if k.sum()>1 else [np.nan,np.nan]; return np.polyval(c,D),np.round(e,1),G
rng=np.random.default_rng(0)
for lv in (.42,.5,.6,.7):
    for jm in (.35,.5):
        X.edges=edges(lv); en,eb=X.gap(*n,jmax=jm)[0]['ext'],X.gap(*B,jmax=jm)[0]['ext']
        bs=lambda D:np.std([X.gap(*(q[i] for q in D),jmax=jm)[0]['ext'] for i in (rng.integers(0,len(D[0]),len(D[0])) for _ in range(20))])
        gn,s1,G1=rb(simN,lv,jm,en); gb,s2,G2=rb(simB,lv,jm,eb)
        print(p,'edge',lv,'|tan|<',jm,'raw nTOF %.2f bench %.2f'%(en,eb),'-> %.1f+-%.1f / %.1f+-%.1f  diff %.1f'%(gn,1.05*bs(n),gb,1.05*bs(B),gn-gb),'sims',G1,s1,G2,s2,flush=True)
