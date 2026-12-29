"""eff12fit.py -- efficiency from the plastic spectrum of capsule tracks: window spectrum (live-corrected) = a x late spectrum (34-74 ms, scaled by the lifetime fit) at gain g + c x Geant4 capture spectrum at gain g (x common scale H). -> eff12fit.csv"""
from eff12 import *; from scipy.optimize import minimize
import eff12; FB=np.arange(3.5,20.01,.05)
def cumh(e,w): return np.r_[0,np.histogram(e,FB,weights=w)[0].cumsum()]
def fit(q,ea,WL,B,gfix=None,H=1.):
    lo,hi=WL; t=q.ms.to_numpy(); e=q.En.to_numpy(); w=(q.w*q.sb).to_numpy(); L=t>=34; mE=e>B[0]
    y=np.histogram(t[mE],E,weights=w[mE])[0]; v=np.histogram(t[mE],E,weights=w[mE]**2)[0]+1e-9; u=E[:-1]>=34; A=np.c_[XT,DT]; C=np.linalg.inv((A[u].T/v[u])@A[u]); p=C@(A[u].T/v[u])@y[u]; k=np.r_[TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU)),hi-lo]; nom=(k@p)/y[u].sum(); en_=(k@C@k)**.5/(k@p)
    cl,cc=cumh(e[L],w[L]),cumh(ea[ea>3.5],np.ones((ea>3.5).sum())); T=lambda c,g:np.diff(np.interp(B/g,FB,c)); m=(t>=lo)&(t<hi); Y=np.histogram(e[m],B,weights=w[m])[0]; V=np.histogram(e[m],B,weights=w[m]**2)[0]+nom**2*np.histogram(e[L],B,weights=w[L]**2)[0]; V=np.maximum(V,np.median(w[m])**2)
    def f(g,full=False):
        M=np.c_[nom*T(cl,g),T(cc,g*H)/T(cc,1.).sum()*Y.sum()]/np.sqrt(V)[:,None]; Ci=np.linalg.inv(M.T@M); b=Ci@M.T@(Y/V**.5); r=((Y/V**.5-M@b)**2).sum(); return (r,b,Ci) if full else r
    if gfix: g,eg=gfix,0.; r,b,Ci=f(g,True); ea_=Ci[0,0]**.5
    else:
        G=np.linspace(.94,1.06,121); R=np.array([f(z) for z in G]); i=int(np.clip(R.argmin(),4,116)); pf=np.polyfit(G[i-4:i+5]-G[i],R[i-4:i+5],2); eg=max(pf[0],1.)**-.5; g=G[i]-np.clip(pf[1]/2/max(pf[0],1.),-.005,.005); r,b,Ci=f(g,True); s=(f(g+.003,True)[1][0]-f(g-.003,True)[1][0])/.006; ea_=np.hypot(Ci[0,0]**.5,s*eg)
    return dict(a=b[0],ea=np.hypot(ea_,b[0]*en_),g=g,eg=eg,c=b[1],chi2=r,ndf=len(Y)-2-(gfix is None),n=int(m.sum()))
WIN=((5,8),(8,12),(5,12),(12,16),(16,20),(20,34))
def tabw(q,a,cl,WL):      # table averaged over the 12B in the window, as a multiplies the 12B rate
    t=np.linspace(*WL,400)[:-1]+.005; return np.average(eff(a,cl,t)[0],weights=np.exp(-t/TAU))
if __name__=='__main__':
    LK=leak(); O=[]
    for law in ('tube','old'):
        D=data(law)
        for a in 'AC':
            for cl in ('par','ded'):
                q0=D[(D.arm==a)&(D.ded==(cl=='ded'))]
                for h in ('all','even','odd'):
                    q=q0 if h=='all' else q0[q0.nrun%2==(h=='odd')]
                    for em in (5.,6.) if h=='all' else (5.,):
                        B=np.r_[np.arange(em,9.01,.4),9.8,10.6,11.6,13.5]
                        for WL in WIN: O.append(dict(law=law,arm=a,cls=cl,half=h,Emin=em,lo=WL[0],hi=WL[1],table=tabw(q,a,cl,WL),**fit(q,LK[a],WL,B)))
    O=pd.DataFrame(O); O['fac']=O.a/O.table; O['efac']=O.ea/O.table; O.to_csv('eff12fit.csv',index=False); pd.set_option('display.width',220); print(O[(O.half=='all')].round(3).to_string())
    for k,z in O.groupby(['law','half','Emin','lo','hi']): w=1/z.efac**2; m=(z.fac*w).sum()/w.sum(); print(k,'fac %.3f +- %.3f chi2 %.1f/3 | g %.4f +- %.4f'%(m,w.sum()**-.5,(((z.fac-m)/z.efac)**2).sum(),(z.g/z.eg**2).sum()/(1/z.eg**2).sum(),(1/z.eg**2).sum()**-.5))
