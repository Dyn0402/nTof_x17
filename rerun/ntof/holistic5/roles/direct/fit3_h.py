"""fit3.py -- joint spectrum x time fit of the three targets, 1-7 MeV, .5 MeV steps; models M0-M5; edge size fixed or free, with / without lead. -> fit3.csv"""
from fit2_h import *
SR=dict(mix=None,Fe=FE,Cu=CU,Cl=CL)
def joint(model,edge,src,q=slice(3,9),shape=1,Lfree=False,sys_=.03,targets=PER,full=False,Lsep=False,over={},dironly=False):
    # vector: P3, W, H3, L, (g,b,w) common gain g per target
    names=['P_none','P_B4C','P_3He','W','H_none','H_B4C','H_3He','L']+['g_none','g_B4C','g_3He','bend','wid']; x0=np.array([1.,1.5,1.1,.5,2.,2.,2.,1.,0,0,0,0,0]); f=(mon if shape else np.ones(9))[:,None]
    fix={}; tie=False
    if model=='M0': fix={0:1,1:1,2:1,3:1,4:1,5:1,6:1}
    if model=='M1': fix={4:1,5:1,6:1}
    if model in('M2','M4','M5'): tie=True; fix={5:0,6:0}
    if model in('M4','M5'): fix.update({0:1,2:1})
    if model=='M5': fix[3]=1
    fix.update(over); free=[i for i in range(13) if i not in fix]
    def full_(y):
        x=x0.copy(); [x.__setitem__(i,v) for i,v in fix.items()]; x[free]=y
        if tie: x[5]=x[6]=x[4]
        return x
    def res(y,parts=False):
        x=full_(y); r=[]; O={}
        for i,p in enumerate(PER):
            if p not in targets: continue
            e=Z[edge if edge=='E_nopb' else('E_3He' if p=='3He' else 'E_none')]; G=Z['G_'+p]; D,V,S=Z['D_'+p],Z['V_'+p],Z['S_'+p]; P,W_,H,L=x[i],x[3],x[4+i],x[7]
            c_=np.array([P,W_]); h=(G[0,0]*c_[:,None,None]).sum(0); n=(G[1,0]*c_[:,None,None]).sum(0); nd=G[1,0][0]*P if dironly else n; c0=np.array([1.5,.6]); v=(G[0,1]*c0[:,None,None]**2).sum(0)+4*(G[1,1]*c0[:,None,None]**2).sum(0)
            if src=='mix': n2=n+(H-1)*nd
            else: t=SR[src]/SR[src][8:24].sum(); n2=n+(H-1)*np.outer(nd[:,8:24].sum(1),t)
            m=(h+n2)*f+L*e[0]; v=v*f**2+e[1]; m=m+x[12]*(m@W-m); d=D+S*(.025*x[8+i]+.015*x[11]*(c-3)/5); z=((reb(d)-reb(m))/np.sqrt(reb(V+v)+(sys_*reb(D))**2))[q]; r.append(z.ravel()); O[p]=(d,m,z)
        r=np.r_[np.concatenate(r),x[8:13]]; 
        if not Lfree: r=np.r_[r,(x[7]-1)/.15]
        return (r,O) if parts else r
    s=least_squares(res,full_(np.zeros(len(free))*0+x0[free])[free],diff_step=1e-3); C=np.linalg.pinv(s.jac.T@s.jac); x=full_(s.x); er=np.zeros(13); er[free]=np.sqrt(np.diag(C)); 
    if tie: er[5]=er[6]=er[4]
    n=len(targets)*12*(q.stop-q.start)-sum(1 for i in free if i<8); return names,x,er,2*s.cost,n,res(s.x,True)[1]
if __name__=='__main__':
    pass

if __name__=='__main__':
    R=[]
    for edge in('lead','E_nopb'):
        for src in('Fe','Cu','Cl','mix'):
            for m in('M2','M3','M4'):
                for do in(False,True):
                    for qn,q in(('3.6-20',slice(3,9)),('1-20',slice(0,9))):
                        nm,x,e,ch,n,O=joint(m,edge,src,q=q,dironly=do); R.append(dict(edge=edge,src=src,bins=qn,model=m+(' dir only' if do else ''),chi2=ch,ndf=n,**{a:f'{x[i]:.2f}+-{e[i]:.2f}' for i,a in enumerate(nm[:8])}))
    R=pd.DataFrame(R); R.to_csv('fit3b.csv',index=False); pd.set_option('display.width',250); print(R.round(0).to_string())
