from fit2 import *; from scipy.optimize import nnls
P=['prod_pre27','prod_lead','prod_nolead']; y,e,Q,nb=get(P); w=np.diff(B)
def comp(spec,lo,syst=.02,tau=29.14,cos=24.,yy=None,pr=True):
    Y,E_=(y/Q,np.sqrt((e/Q)**2+(syst*y/Q)**2)) if yy is None else yy; m=B[:-1]>=lo-1e-6
    A=np.stack([sh(k,d) for k,d in spec]+[np.exp(-B[:-1]/tau)-np.exp(-B[1:]/tau)],1); n=A.sum(0); X=(A/n)[m]/E_[m][:,None]; t=(Y-cos*w*1e-3*nb/Q)[m]/E_[m]; x,_=nnls(X,t); r=X@x-t
    if pr: print(lo,[(k,d) for k,d in spec],np.round(x,1),'chi2 %.0f/%d'%((r**2).sum(),m.sum()-len(x)))
    return x,r
if __name__=='__main__':
    for lo in(1,2,3.5):
        for sp in ([(.5,0.)],[(0.,0.)],[(0.,.268)],[(.5,0.),(0.,0.)],[(.5,0.),(0.,.268)],[(.5,0.),(.5,.268)],[(.5,0.),(0.,.115)],[(.5,0.),(0.,.064)],[(.5,0.),(0.,.064),(0.,.268)],[(.5,0.),(0.,0.),(.5,.268),(0.,.268)]): comp(sp,lo)
