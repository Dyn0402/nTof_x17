"""glob.py -- toys with common and separate errors: chi2-like deviance and smallest p over all classes inside 20 mm. -> glob.txt"""
import numpy as np,pandas as pd; from scipy.stats import poisson,fisher_exact
T=pd.read_csv('pred.csv'); CL=['std_reg_in','std_abv_in','height_reg_in','height_abv_in','doca_reg_in','doca_abv_in']; q=pd.read_csv('../cross/pred_open.csv'); q=q[q['var'].str.startswith('main')&q.cls.isin(CL)]
def run(m,n,cr,sim,t,reg,oth,nm,G=400000,seed=1,tr=.08,ph=1.):
    g=np.random.default_rng(seed); k=len(m); mm=m+g.normal(size=(G,k))*np.hypot(sim,.0)+g.normal(size=(G,2))[:,t]*.06*cr+g.normal(size=(G,1))*tr*cr+g.normal(size=(G,1))*ph*1.45*reg*(t==0)+g.normal(size=(G,1))*.3*oth*(t==0); mm=np.clip(mm,.05,None); y=g.poisson(mm)
    dv=lambda y:2*(m-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/m),0)); D=dv(y); d0=dv(n)
    # tests: 12 cells, 6 sums over time; two-sided p from the toys themselves
    A=np.c_[y,y[:,:k//2]+y[:,k//2:]]; a=np.r_[n,n[:k//2]+n[k//2:]]; P=np.zeros_like(A,float); p0=[]
    for i in range(A.shape[1]):
        c=np.bincount(A[:,i].astype(int),minlength=int(a[i])+2)/G; lo=np.cumsum(c); hi=1-lo+c; ts=np.minimum(1,2*np.minimum(lo,hi)); P[:,i]=ts[A[:,i].astype(int)]; p0.append(ts[int(a[i])])
    p0=np.array(p0); mn=P.min(1); early=(A[:,0]<=a[0]).mean(); r=dict(model=nm,exp=m.sum(),seen=n.sum(),deviance=d0.sum(),toy=D.sum(1).mean(),p_all=(D.sum(1)>=d0.sum()).mean(),p_early_region=early,min_p=p0.min(),min_at=int(p0.argmin()),p_min_global=(mn<=p0.min()).mean(),p_early_region_look=(mn<=2*early).mean(),err_region=mm[:,[0,k//2]].sum(1).std())
    s=[i for i in range(k)]; six=[0,2,4]; ix=[i+j*(k//2) for j in (0,1) for i in six]; r['p_six']=(D[:,ix].sum(1)>=d0[ix].sum()).mean(); r['tot']=((y.sum(1)<=n.sum()).mean()); r['region_all']=(A[:,k]<=a[k]).mean(); 
    # time shape inside each class free of the class norm: early vs late region x above (Fisher)
    return r,p0
R=[]
def pack(f): z=[f.set_index(['cls','t']).loc[[(c,t) for c in CL]] for t in (0,1)]; return pd.concat(z)
a=pack(T); reg=np.array([c in('std_reg_in','doca_reg_in') for c,_ in a.index]); t=np.array([i for _,i in a.index])
r,p=run(a.exp.to_numpy(),a.seen.to_numpy(),a.cross.to_numpy(),a.sim.to_numpy(),t,reg,a.other.to_numpy(),'own'); R.append(r); print(dict(zip([str(i) for i in a.index]+CL,p.round(3))))
q=q.assign(t=(q.win=='26-76').astype(int),seen=q.data,sim=q.e_sim); b=pack(q); r,p=run(b.exp.to_numpy(),b.seen.to_numpy(float),b.cross.to_numpy(),b.sim.to_numpy(),t,reg,b.other.to_numpy(),'cross'); R.append(r)
import os
if os.path.exists('pred_comb.csv'): c=pack(pd.read_csv('pred_comb.csv')); r,p=run(c.exp.to_numpy(),c.seen.to_numpy(),c.cross.to_numpy(),c.sim.to_numpy(),t,reg,c.other.to_numpy(),'own + ion sample'); R.append(r); print(dict(zip([str(i) for i in c.index]+CL,p.round(3))))
print(pd.DataFrame(R).round(4).T.to_string()); print('Fisher',fisher_exact([[7,41],[21,40]])[1],'vs ring',fisher_exact([[7,77],[21,75]])[1])
