"""fine.py -- hard pulses (3-7 MeV, all classes) in 128 time bins per decade, 10 us - 3 ms; smooth part = spline in log t; each element's capture cross section as template (thin), and the same with the peak flattened (thick). Global p from toys over all elements, both variants, three targets.
-> fine_<target>.csv, res_fit.csv, figure data"""
import sys; from common import *; from scipy.interpolate import BSpline
ND=128; FT=10*10**(np.arange(0,int(2.5*ND)+1)/ND); X=np.load('xs.npz'); EG=X['EG']; EL=[k for k in X.files if k!='EG']; TC_=np.sqrt(FT[1:]*FT[:-1]); LT=np.log10(TC_); RES=float(os.environ.get('RES','.012'))          # rms of ln t
TLO=float(os.environ.get('TLO','10')); rg=np.random.default_rng(5)
def tmplt(z,thick):
    s=X[z]; s=s if not thick else 1-np.exp(-s/s[(EG>.5)&(EG<2e4)].max()*5)
    lg=np.linspace(np.log(FT[0])-.2,np.log(FT[-1])+.2,60001); E=(72.2985*19.5/np.exp(lg))**2; y=np.interp(E,EG,s); d=lg[1]-lg[0]; w=int(4*RES/d); k=np.exp(-.5*(np.arange(-w,w+1)*d/RES)**2); y=np.convolve(y,k/k.sum(),'same'); c=np.cumsum(y)*d; return np.diff(np.interp(np.log(FT),lg,c))/np.diff(np.log(FT))
KN=float(os.environ.get('KN','6'))       # knots per decade
kn=np.arange(1,3.51,1/KN); kn=np.r_[[kn[0]]*3,kn,[kn[-1]]*3]; B=BSpline.design_matrix(np.clip(LT,1,3.4999),kn,3).toarray(); B=B[:,B.sum(0)>0]; use=TC_>TLO
T={(z,k):tmplt(z,k) for z in EL for k in(0,1)}
def fit(y,cols=None):
    """weighted linear fit of y/smooth"""
    v=np.maximum(y,1); M=B if cols is None else np.c_[B,cols]; W=(M/v[:,None]**.5)[use]; p,*_=np.linalg.lstsq(W,(y/v**.5)[use],rcond=None); m=M@p; 
    for _ in range(2): v=np.maximum(m,1); W=(M/v[:,None]**.5)[use]; p,*_=np.linalg.lstsq(W,(y/v**.5)[use],rcond=None); m=M@p
    return p,m,(((y-m)**2/np.maximum(m,1))[use]).sum(),W
def scan(y):
    p0,m0,c0,_=fit(y); o=[]; v=np.maximum(m0,1); Bw=(B/v[:,None]**.5)[use]; Qm,_=np.linalg.qr(Bw); r=((y-m0)/v**.5)[use]
    for k,t in T.items():
        c=t*m0; c=c/c[use].max(); cw=(c/v**.5)[use]; cw=cw-Qm@(Qm.T@cw); n=(cw**2).sum(); a=(cw*r).sum()/n; o.append((k[0],k[1],a,n**-.5,a*n**.5,a*(c*0+c)[use].sum()))
    return m0,c0,o
if __name__=='__main__':
    R=[]; mx=[]
    for tg in('none','B4C','3He'):
        D=load(tg); N,Q,nb=count(D,FT); y=N.sum(0); m0,c0,o=scan(y); print(tg,'Q %.0f'%Q,'counts',y.sum(),'chi2 smooth',round(c0),'for',use.sum()-B.shape[1]); pd.DataFrame(dict(lo=FT[:-1],hi=FT[1:],n=y,smooth=m0)).to_csv(f'fine_{tg}.csv',index=False)
        for z,k,a,e,s,tot in o: R.append(dict(target=tg,el=z,thick=k,peak_counts=a,err=e,sig=s,frac_at_peak=a/m0[use][np.argmax((T[z,k]*m0)[use])],per7e12=tot/Q))
        for _ in range(400): yy=rg.poisson(m0*1.).astype(float); mx.append((tg,max(x[4] for x in scan(yy)[2])))
    R=pd.DataFrame(R); R.to_csv('res_fit.csv',index=False); print(R.sort_values('sig',ascending=False).head(16).round(3).to_string()); print(R.sort_values('sig').head(5).round(3).to_string()); mx=pd.DataFrame(mx,columns=['t','m']); M=np.sort(mx.m); print('toy max per target: median %.2f 95%% %.2f ; '%(np.median(M),M[int(.95*len(M))]),{t:np.round(np.sort(g.m.to_numpy())[[200,380,396]],2) for t,g in mx.groupby('t')})
    for z in('Cl','Mn','Cu','W','Ag','Co','Bi'): print(R[(R.el==z)].round(3).to_string(header=False,index=False))
