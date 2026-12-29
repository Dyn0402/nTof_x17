"""pred.py -- own expectation for all classes. Crossing term: own geometry, smearing and weights (births even in height, carbon mass); normalised to a chosen band. Two-electron term from cross/pred_open.csv. Errors: bootstrap over runs-and-events. -> pred.csv"""
import sys; from cnt import *; sys.path.insert(0,CR)
CM=dict(pl=1.,wa=.25,li=2.164,ls=.827); PT=dict(pl='plastic',wa='wall',li='liquid',ls='lsvessel'); TOTB=85985.
def hw(c,by,mode='flat'):
    if mode=='used': return np.ones(len(by))
    y=pd.read_csv(f'{H4}pts_{PT[c]}.csv').y_mm.to_numpy(); 
    if c in ('li','ls'): return np.exp(-.005*by)/np.exp(-.005*y).mean()
    h=150 if c=='pl' else 250; e=np.linspace(-h,h,21); p=np.histogram(y,e)[0]/len(y)*20; q=1/np.maximum(p,.02); 
    k=1. if mode=='flat' else np.exp(float(mode)*by/240); kn=1. if mode=='flat' else np.exp(float(mode)*np.linspace(-h,h,999)/240).mean(); return q[np.clip(np.digitize(by,e)-1,0,19)]*k/kn
FLD=dict(pl=85985,wa=38871,li=139281,ls=53675)
def spec(T): s=lambda t:np.sqrt(t*t+2*t*.511)*(t+.511)*(13.369-t)**2; t=np.linspace(3.5,13.369,4000); return np.where(T<7.7,1/4.2/(s(T)/(s(t).sum()*(t[1]-t[0]))),0)
def load(mode='flat',cm=CM):
    S=pd.read_parquet(CR+'cache/sim.parquet').reset_index(drop=True); w=S.w0.to_numpy().copy()
    for c in CM: m=(S.cls==c).to_numpy(); w[m]*=TOTB*cm[c]/FLD[c]*hw(c,S.by[m].to_numpy(),mode)
    return S,w
RG='all20200'; FE=.265*.0+None if False else None
def frac():
    import json; cj=json.load(open(CR+'cache/clsw.json')); return 1-cj['r12']/(cj['r12']+sum(cj['p1']))
O=pd.read_csv(CR+'pred_open.csv'); O=O[O['var'].str.startswith('main')].set_index(['cls','win']).other
def two_e(N,k,t):
    b=N[k][1]+N[k][2]; b=b[:2].sum() if t==0 else b[2]; return max(O.get((k,('8-26','26-76')[t]),b)-b,0),b
def predict(S,w,N,ns=8,seed=1,band='sb',f=None,cs=None):
    """returns {class: (exp early, late)}, summed crossing weights per event for the errors"""
    f=frac() if f is None else f; r=np.random.default_rng(seed); g=spec(S['T'].to_numpy()); C=[sim(S,r) for _ in range(ns)]; M={k:np.mean([c[k] for c in C],0) for k in C[0]}; a=w/ (w*M[RG]).sum(); b=w*g; b=b/(b*M[RG]).sum(); W=[(1-f)*a+f*b,a]; return M,W
def out(M,W,N,band='sb'):
    R={}
    for t in (0,1):
        n=N[band][0][:2].sum() if t==0 else N[band][0][2]; te,b=two_e(N,band,t) if band!='far' else (0,two_e(N,band,t)[1]); X=n-b-te; nm=X/(W[t]*M[band]).sum()
        for k in M: te_,b_=two_e(N,k,t); R[k,t]=(nm*(W[t]*M[k]).sum(),te_+b_,N[k][0][:2].sum() if t==0 else N[k][0][2],np.sqrt(n)/X)
    return R
def boot(S,M,W,N,band='sb',n=200,seed=3):
    r=np.random.default_rng(seed); ev=pd.factorize(S.cls+S.part+S.f.astype(str)+'_'+S.event.astype(str))[0]; A={}
    for _ in range(n):
        m=r.poisson(1,ev.max()+1)[ev]
        for t in (0,1):
            d=(W[t]*m*M[band]).sum()/(W[t]*M[band]).sum()
            for k in M: A.setdefault((k,t),[]).append((W[t]*m*M[k]).sum()/d)
    return {k:np.std(v)/max(np.mean(v),1e-12) for k,v in A.items()}
def table(S,w,N,**k):
    M,W=predict(S,w,N,**k); R=out(M,W,N); B=boot(S,M,W,N); return pd.DataFrame([dict(cls=c,t=t,seen=v[2],cross=v[0],other=v[1],exp=v[0]+v[1],sim=B[c,t]*v[0],sb=v[3]*v[0]) for (c,t),v in R.items()]),M,W
if __name__=='__main__':
    pd.set_option('display.width',220); N=data(); S,w=load(); T,M,W=table(S,w,N); T['z']=(T.seen-T.exp)/np.sqrt(T.exp+T.sim**2+T.sb**2); T.to_csv('pred.csv',index=False); print('early photon share',frac()); print(T.pivot(index='cls',columns='t',values=['seen','exp','sim','sb','z']).round(2).to_string())
    print('largest single event weights in std_reg_in',np.sort((W[1]*M['std_reg_in']))[::-1][:5]/(W[1]*M['std_reg_in']).sum(),'neff',(W[1]*M['std_reg_in']).sum()**2/((W[1]*M['std_reg_in'])**2).sum())
    print('norm bands: region expected'); 
    for b in ('sb','sball','far','all20200','std_reg_out'): R=out(M,W,N,b); print(b,[(k,[round(R[k,t][0]+R[k,t][1],1) for t in (0,1)]) for k in ('std_reg_in','std_abv_in','height_reg_in','doca_reg_in')])
    print('per run'); 
    for f in range(3):
        m=((S.f==f)|(S.part=='in')).to_numpy(); q=np.where(S.part=='in',1.,m*3.); R=out(M,[x*q for x in W],N); print(f,[(k,[round(R[k,t][0]+R[k,t][1],1) for t in (0,1)]) for k in ('std_reg_in','std_abv_in','height_reg_in','doca_reg_in')])
    print('variants')
    for nm,md,cm in (('births as used','used',CM),('height slope -.3','-.3',CM),('slope +.3','.3',CM),('slope -.6','-.6',CM),('point weights of pairs2, flat','flat',dict(pl=1,wa=.452,li=1.62,ls=.624)),('wall x1.3','flat',dict(CM,wa=.325)),('liq+ves x.5','flat',dict(CM,li=1.08,ls=.41)),('liq+ves x1.5','flat',dict(CM,li=3.25,ls=1.24))):
        S2,w2=load(md,cm); M2,W2=predict(S2,w2,N,ns=4); R=out(M2,W2,N); print(nm,[(k,[round(R[k,t][0]+R[k,t][1],1) for t in (0,1)]) for k in ('std_reg_in','std_abv_in','height_reg_in','doca_reg_in','height_abv_out')])
