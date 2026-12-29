"""p5.py -- captrk's pair expectation again from the digitised events: own estimate and bootstrap over DIFFERENT events; kinematics; combination of chambers by sums"""
import numpy as np,pandas as pd; e=pd.read_parquet('dig/events.parquet'); T=pd.read_parquet('dig/truth.parquet'); rng=np.random.default_rng(5); print(e.groupby(['arm','src','kind']).agg(n=('y','size'),ev=('key0','nunique'),y=('y','mean'),f1=('f1','mean'),sf0=('keep','mean')).round(3)); print(T.columns.tolist(),T.groupby(['arm','src','kind']).size())
ST=np.r_[24,40,60,80,120,180,1e4]; KB=[.3,.5,.8,1.2,1.8,2.5]
P=pd.read_csv('pairs_final.csv').query("half=='all'"); G4=dict(A=2,C=3); R={}
for a in 'AC':
    p=e[(e.arm==a)&(e.kind=='pair')&(e.s>=24)]; b=p[p.src=='12B']; c=p[p.src!='12B']
    # logistic regression in log s, log s^2, log ke2, source
    X=lambda q,kn=True:np.c_[np.ones(len(q)),np.log(q.s),np.log(q.s)**2,(np.log(np.maximum(q.ke2,.05)) if kn else 0*q.s),(np.log(np.maximum(q.ke2,.05))**2 if kn else 0*q.s),(q.src!='12B').astype(float)]
    def logi(q,kn,w):
        x=X(q,kn); y=q.keep.to_numpy(float); be=np.zeros(6)
        for _ in range(30): m=1/(1+np.exp(-x@be)); H=(x*(w*m*(1-m))[:,None]).T@x+1e-6*np.eye(6); be=be+np.linalg.solve(H,x.T@(w*(y-m)))
        return be
    for kn in(False,True):
        be=logi(p,kn,np.ones(len(p))); u,ix=np.unique(p.key0.astype(str)+p.src,return_inverse=True); B=[]
        def ratio(be): z=c.assign(src='12B'); m0=1/(1+np.exp(-X(z,kn)@be)); m1=1/(1+np.exp(-X(c,kn)@be)); return m1.mean()/m0.mean()
        B=[ratio(logi(p,kn,rng.poisson(1,len(u))[ix].astype(float))) for _ in range(150)]; print(a,'captures/12B at equal separation'+(' and energy' if kn else ''),'%.3f +- %.3f'%(ratio(be),np.std(B)))
    # capture pair efficiency (all separations), bootstrap by event
    c=e[(e.arm==a)&(e.src=='capsule')&(e.kind=='pair')]; g=c.groupby('key0').y.agg(['sum','size']).to_numpy(); W=rng.poisson(1,(2000,len(g))); y=(W@g[:,0])/(W@g[:,1]); print(a,'capsule pair efficiency %.3f, relative error %.3f'%(g[:,0].sum()/g[:,1].sum(),y.std()/y.mean()))
    c=e[(e.arm==a)&(e.src=='frames')&(e.kind=='pair')]; g=c.groupby('key0').y.agg(['sum','size']).to_numpy(); W=rng.poisson(1,(2000,len(g))); y=(W@g[:,0])/np.maximum(W@g[:,1],1); print(a,'frames %.3f rel %.3f n %d'%(g[:,0].sum()/g[:,1].sum(),y.std()/y.mean(),len(g)))
for lo,hi in((8,12),(12,25),(8,25)):
    q=P[(P.lo==lo)&(P.hi==hi)&(P.arm!='both')].set_index('arm'); xe=dict(A=.075,C=.07); ed=np.hypot(q.stat,q.sys); ex=np.array([np.hypot(q.eexp[a],q.exp[a]*xe[a]) for a in 'AC'])
    w=np.array([1,1.]); r=(q.data.sum())/(q.exp.sum()); er=r*np.sqrt((ed**2).sum()/q.data.sum()**2+(ex**2).sum()/q.exp.sum()**2+.05**2); r12=q.data.sum()/q.exp_12Beff.sum(); cal=(q.exp*q.cal).sum()
    print(lo,hi,'sums: %.2f +- %.2f ; 12B table %.2f ; scaled to late 12B %.2f'%(r,er,r12,q.data.sum()/cal),'A-C log difference %.2f sigma'%(np.log(q.ratio['C']/q.ratio['A'])/np.sqrt(sum((ed[a]/q.data[a])**2+(q.eexp[a]/q.exp[a])**2+xe[a]**2 for a in 'AC'))))
X=pd.read_csv('exp_second.csv'); print(X[X.eff=='own eff'][['arm','src','pair','near','xray','false','total']].round(3))
