"""joint.py -- six cells (standard, height-only, doca-only region; early, late) together, and the split, with common and separate errors of the expectation. -> joint.csv"""
import numpy as np,pandas as pd; from scipy.stats import fisher_exact
q=pd.read_csv('pred_open.csv'); r=[]
for v in ('main: flat, carbon, s 0','s 15 mrad','births as used, carbon','OLD: aim box, s 43'):
    z=q[(q['var']==v)&q.cls.isin(['std_reg_in','height_reg_in','doca_reg_in'])]; m,n=z.exp.to_numpy(),z.data.to_numpy(float); g=np.random.default_rng(1); N=200000; e=np.hypot(z.e_sim,.05*z.cross); al=np.where((z.cls!='height_reg_in')&(z.win=='8-26'),1.45,0.); mm=np.clip(m+g.normal(size=(N,6))*e.to_numpy()+g.normal(size=(N,1))*.09*z.cross.to_numpy()+g.normal(size=(N,1))*al,.05,None); y=g.poisson(mm); d=lambda y:2*(m-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/m),0)); D=d(y).sum(1)
    row=dict(var=v,expected=m.sum(),seen=n.sum(),deviance=d(n).sum(),toy=D.mean(),p_joint=(D>=d(n).sum()).mean())
    for w in ('8-26','26-76'): k=(z.win==w).to_numpy(); row['p_'+w]=(d(y)[:,k].sum(1)>=d(n)[k].sum()).mean()
    k=((z.cls=='std_reg_in')&(z.win=='8-26')).to_numpy(); row['p_low_std_early']=(y[:,k][:,0]<=n[k][0]).mean(); k=(z.cls=='std_reg_in').to_numpy(); row['p_low_std_all']=(y[:,k].sum(1)<=n[k].sum()).mean(); row['err_early']=mm[:,((z.cls=='std_reg_in')&(z.win=='8-26')).to_numpy()].std(); row['err_all']=mm[:,k].sum(1).std(); r.append(row)
R=pd.DataFrame(r); R.to_csv('joint.csv',index=False); print(R.round(4).T.to_string()); print('early / late, region against > 164.5 deg inside 20 mm: Fisher p',fisher_exact([[7,41],[21,40]])[1])
