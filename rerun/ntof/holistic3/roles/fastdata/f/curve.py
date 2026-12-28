"""curve.py -- 12B yield against the plastic cut: x(cut) of split.csv against a model  x = none(cut) + 8Li + N a_disc(cut)/A12(cut) with one relative energy shift delta between B4C runs and reference, and the no-target points with their errors. Shows how much shift explains the rise. -> f/curve.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/fastdata'); import numpy as np,pandas as pd
from scipy.optimize import least_squares
C=['3.3','4','5','6','7']; c=np.array([3.3,4,5,6,7])
S=pd.read_csv('split.csv'); S=S[(S.cfg=='B4C')&(S.sel=='all')&(S.t0==6)].copy(); S['k']=S.cut.astype(str).str.replace('.0','',regex=False)
A=pd.read_csv('f/accept.csv').groupby(['sample','cut']).p1000.sum().unstack(0); A.index=A.index.astype(str).str.replace('.0','',regex=False)
no=np.array([.160,.170,.178,.171,.165]); en=np.array([.015,.017,.025,.034,.06])
def run(ref,sample):
    s=S[S.ref==ref].set_index('k').loc[C]; x=s.x.to_numpy(float); ex=s.ex.to_numpy(float); A12=s.A12.to_numpy(float); a=A.loc[C,sample].to_numpy()/1e3; la=np.log(A12); O=[]
    sl=-np.gradient(la,c)*c          # d ln A12 / d ln E
    # independent part of the counts above each cut (nested): use differences
    def res(p,fix=None): N,d,f=p; mod=(no*(1+f*en/no)+.006+N*a/A12)*np.exp(sl*d); r=(x-mod)/np.hypot(ex,.0); return np.r_[r,(d/.03),f]
    o=least_squares(res,[300,0,0]); Cv=np.linalg.inv(o.jac.T@o.jac); o0=least_squares(lambda q:res([q[0],0,q[1]]),[300,0]); C0=np.linalg.inv(o0.jac.T@o0.jac)
    return dict(ref=ref,sample=sample,N=o.x[0],eN=Cv[0,0]**.5,shift=o.x[1],eshift=Cv[1,1]**.5,none_pull=o.x[2],chi2=2*o.cost,N_noshift=o0.x[0],chi2_noshift=2*o0.cost,N33=(x[0]-no[0]-.006)*A12[0]/a[0],**{f'N{q}':round((x[i]-no[i]-.006)*A12[i]/a[i]) for i,q in enumerate(C)})
if __name__=='__main__':
    R=pd.DataFrame([run(r,s) for r in('3Hew','prod') for s in A.columns if s[0]=='F']); R.to_csv('f/curve.csv',index=False); print(R.round(3).to_string())
