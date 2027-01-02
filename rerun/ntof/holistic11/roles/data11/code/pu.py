"""pu.py -- pile-up from the overlays. In each bin hard counts per proton = n (1 + a I - b I^2), I = total intensity in 7e12 p (single, double, triple overlays of both classes). The ratio of each overlay to the sum of its own members is used, so bunch statistics cancel.
R_m(I; f) = (1 + a I - b I^2)/(1 + a f I - b f^2 I^2), f = 1/2, 1/3. a(t), b(t) fitted in time groups of bins -> pu.npz: a, b, cov per target and amplitude (fit, height), correction for par and ded ; also C3: PSA / mine in the same bunches"""
from common import *; from scipy.optimize import curve_fit
RR={'none':(224345,),'B4C':(224450,),'3He':(224457,224459)}; OUT={}
def tab(rs):
    K=[];C=[]
    for r in rs:
        try: z=np.load(f'r_{r}.npz')
        except Exception: continue
        K.append(np.c_[z['TK'],np.full(len(z['TK']),r)]); C.append(z['TC'].sum(1))     # sum of bars: [amp,gain,NT]
    return np.concatenate(K),np.concatenate(C)
if __name__=='__main__':
    for tg,rs in RR.items():
        try: K,C=tab(rs)
        except ValueError: continue
        print(tg,'bunches',[(int(c),int(((K[:,0]==1)&(K[:,1]==c)).sum())) for c in(0,1)])
        q=lambda s:np.where(s>0,s/7e12,np.nan)
        for am,nm in((1,'fit'),(0,'height')):
            A=np.zeros((26,2)); V=np.zeros((26,2,2)); P=[]
            for k in range(26):
                if TB[k]>7600: A[k]=0; continue
                j=slice(max(0,k-1)+3,k+2+3) ; X=[];Y=[];E=[]; row=[TB[k]]
                for c in(0,1):
                    for m in(2,3):
                        s=(K[:,0]==m)&(K[:,1]==c); u=(K[:,0]==-m)&(K[:,1]==c); a=C[s][:,am,1,j].sum(1); b=C[u][:,am,1,j].sum(1)
                        if len(a)<2: row+=[np.nan]*2; continue
                        I=np.nanmean(q(K[s][:,3])) if np.isfinite(q(K[s][:,3])).any() else (.59,1.21)[c]*m; d=a-b; r=a.sum()/b.sum(); se=(d-(r-1)*b).std(ddof=1)*len(d)**.5/b.sum()*(1.4 if m==3 else 1.2); se=max(se,1/b.sum()**.5*.3); X.append((I,1/m)); Y.append(r); E.append(se); row+=[r-1,se]
                X=np.array(X).T; f=lambda x,a,b:(1+a*x[0]-b*x[0]**2)/(1+a*x[1]*x[0]-b*(x[1]*x[0])**2)
                try: p,cv=curve_fit(f,X,Y,(.05,.0),sigma=E,absolute_sigma=True)
                except Exception: p,cv=np.zeros(2),np.eye(2)
                if p[1]<0 or len(Y)<3: p1,cv1=curve_fit(lambda x,a:f(x,a,0.),X,Y,(.05,),sigma=E,absolute_sigma=True); p=np.r_[p1,0]; cv=np.array([[cv1[0,0],0],[0,0]])
                A[k]=p; V[k]=cv; pp=[p[0]*i-p[1]*i*i for i in(.59,1.213)]; ep=[(np.array([i,-i*i])@cv@np.array([i,-i*i]))**.5 for i in(.59,1.213)]; P.append(row+[p[0],p[1],pp[0],ep[0],pp[1],ep[1]])
            OUT[f'a_{tg}_{nm}']=A; OUT[f'v_{tg}_{nm}']=V
            print(tg,nm); print(pd.DataFrame(P,columns='t 2par e1 3par e2 2ded e3 3ded e4 a b P_par ep P_ded ed'.split()).round(3).to_string(index=False))
    np.savez('pu.npz',**OUT)
