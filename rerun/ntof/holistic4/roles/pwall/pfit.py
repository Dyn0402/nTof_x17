"""pfit.py -- P(wall | plastic) from wide_*.parquet with +-40 ns and with the old +-12 ns: raw late value, the 12B part of a time fit, and the early part (1.2-20 ms, 12B and constant removed). -> pfit.csv, p_early.csv"""
import numpy as np,pandas as pd; from scipy.optimize import curve_fit
D=pd.concat([pd.read_parquet(f'wide_{i}.parquet') for i in(0,1)]); Q=D.groupby('f').ppp.first().sum(); D=D[(D.E>=D.Eo)]; D['hit']=D.x>1; T=29.14; R=[]; print('protons/7e12',Q,len(D))
D['w40']=((D.hit-D.acc)/(1-D.acc)).astype('f4'); D['w12']=D.n12.astype('f4')
def fit(x,wt,t0,tail):
    e=np.arange(t0,79.1,2.); X=T*(np.exp(-e[:-1]/T)-np.exp(-e[1:]/T)); dt=np.diff(e); r=[]
    for v in(wt,1-wt):
        h=np.histogram(x.t,e,weights=v)[0]; s=np.sqrt(np.maximum(np.histogram(x.t,e,weights=v**2)[0],1))
        if tail: f=lambda t,B,c,a,u:B*X+c*dt+a*u*(np.exp(-(e[:-1]-t0)/u)-np.exp(-(e[1:]-t0)/u)); p0=[h.sum()/X.sum(),h[-1]*.02,h[0]*.2,6.]; bd=([0,0,0,2],[np.inf]*3+[15])
        else: f=lambda t,B,c:B*X+c*dt; p0=[h.sum()/X.sum(),0.]; bd=([0,0],[np.inf]*2)
        p,c=curve_fit(f,e[:-1],h,p0,s,absolute_sigma=True,bounds=bd,maxfev=20000); r+=[p[0],c[0,0]**.5,(((h-f(0,*p))/s)**2).sum(),p[1]]
    P=r[0]/(r[0]+r[4]); return P,np.hypot(r[1]*r[4],r[5]*r[0])/(r[0]+r[4])**2,r[2],r[6],len(X),r[0]/Q*T,r[4]/Q*T
for arm in(-1,0,1,2,3):
    a=D if arm<0 else D[D.arm==arm]
    for lo,hi in((3,9),(3,3.6),(3.6,4.4),(4.4,5.5),(5.5,7),(7,9),(9,14)):
        q=a[(a.E>=lo)&(a.E<hi)&(a.t>=20)]
        for w in('w12','w40'):
            l=q[(q.t>=45)&(q.t<78)]; P=l[w].mean(); o=dict(arm='all' if arm<0 else 'ABCD'[arm],E=f'{lo}-{hi}',win=w,P45=P,e45=(P*(1-P)/len(l))**.5)
            for n,(t0,tl) in dict(c45=(45,0),t25=(25,1),t30=(30,1)).items(): z=fit(q[q.t>=t0],q[q.t>=t0][w].to_numpy(),t0,tl); o['P_'+n]=z[0]; o['e_'+n]=z[1]; o['chi_'+n]=f'{z[2]:.0f},{z[3]:.0f}/{z[4]}'
            o['N_wall']=z[5]; o['N_no']=z[6]; R.append(o)
R=pd.DataFrame(R); R.to_csv('pfit.csv',index=False); pd.set_option('display.width',250); print(R[(R.arm=='all')|(R.E=='3-9')].round(4).to_string())
E_=[]; ex=lambda a,b:np.exp(-a/T)-np.exp(-b/T)
for arm in(-1,0,1,2,3):
    a=D if arm<0 else D[D.arm==arm]
    for lo,hi in((3,8),(3,4),(4,5.5),(5.5,8)):
        q=a[(a.E>=lo)&(a.E<hi)]; L=q[(q.t>=32)&(q.t<79)]
        for t0,t1 in((1.2,2),(2,4),(4,7),(7,12),(12,20),(1.2,20)):
            x=q[(q.t>=t0)&(q.t<t1)]; k=ex(t0,t1)/ex(32,79); n=len(x)-k*len(L); o=dict(arm='all' if arm<0 else 'ABCD'[arm],E=f'{lo}-{hi}',t=f'{t0}-{t1}',n=n/Q,acc=x.acc.mean())
            for w in('w12','w40'): p=x[w].sum()-k*L[w].sum(); o[w]=p/n; o['e'+w]=(x[w].abs().sum())**.5/n
            E_.append(o)
E_=pd.DataFrame(E_); E_['r']=E_.w40/E_.w12; E_.to_csv('p_early.csv',index=False); print(E_[(E_.arm=='all')|((E_.E=='3-8')&(E_.t=='1.2-20'))].round(4).to_string())
