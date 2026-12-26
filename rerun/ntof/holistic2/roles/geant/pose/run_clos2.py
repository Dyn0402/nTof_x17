"""why is dx low by ~2 mm? chi2 at the TRUE parameters against the minimum, other starts, and pure statistics (errors without the assumed systematic part)"""
from clos import *; O=[]; J=(10.9,7.); M=Model('ACDB','p10',1,files=range(0,18),extra=X,seed=3); TR=(C0['x'],C0['z'],C0['ax'],C0['az'],C0['x']+J[0],C0['z']+J[1])
def chi(M,data,q,wid=1.):
    M.wid=wid; c=0
    for a in 'ACDB': m=M.curve(a,q); r=m[:,0]-data[a][:,0]; k=np.isfinite(r)&(HH<20); V=cov(np.where(k,data[a][:,1]**2+m[:,1]**2,1.),a)[np.ix_(k,k)]; c+=r[k]@np.linalg.inv(V)@r[k]; print('   ',a,'model - pseudo-data at the truth',r.round(2))
    return c
for i,s in enumerate((range(18,24),range(24,30))):
    d=pseudo('p10',s,J,1.,71+i); print('set',i,'chi2 at the truth %.1f'%chi(M,d,TR),flush=True)
    for n,st in (('start at the truth',TR),('start (14,9)',(-17,-10,0.,.13,-3,-1))): O.append(show2(f'set {i} width fixed 1, {n}',fit7(M,d,start=st,free=False)[0]))
pd.DataFrame(O).to_csv('clos_2.csv',index=False)
