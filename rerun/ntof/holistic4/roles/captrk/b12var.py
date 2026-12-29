"""b12part.py -- the 12B part of the capsule tracks between 12 and 34 ms from the spectrum in the plastics, in the selection of the capsule peak.  Counts are corrected for live time and early efficiency.
a = 12B part / extrapolation of the lifetime fit (34-74 ms, tau 29.14 ms + constant).  Free per arm and time bin: a, gain g of the plastics, captures c.  -> b12part.csv"""
from rates import *; from scipy.optimize import minimize_scalar
import os; SB=float(os.environ.get("SB",".8")); T1=float(os.environ.get("T1","9")); T2_=float(os.environ.get("T2","12")); PX=float(os.environ.get("PX","40")); TB=int(os.environ.get("TB","0")); TG=os.environ.get("TG",""); LT=float(os.environ.get("LT","34"))
E=np.r_[T1,14,16,20,25,30,34,40,46,54,64,74.]; CB=[(12,14),(14,16),(16,20),(20,25),(25,34)]; d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','plastic_mv_this_arm']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&d.ms.between(T1,74)&d.plastic_mv_this_arm.notna()]; O=[]; FS={}
X=lambda lo,hi:TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU)); FINE=400
for a in 'AC':
    g=d[d.arm==a]; px=g.x_local-ZM*g.tanx; g=g.assign(px=(px-np.median(px[g.ms>40])).abs()).sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id'])
    for cl in ('both',):
        for h in ('all','even','odd'):
            q=g if cl=='both' else g[(g.intensity_e10>=600)==(cl=='ded')]; q=q if h=='all' else q[q.nrun%2==(h=='odd')]; 
            if cl!='both' and h!='all': continue
            de=(q.intensity_e10>=600).to_numpy(); w=np.zeros(len(q)); t=q.ms.to_numpy()
            for k,m in (('ded',de),('par',~de)): w[m]=1/live(k,t[m])[0]/eff(a,k,t[m])[0]
            w=w*np.where(q.px<PX,1.,np.where((q.px>60)&(q.px<110),-SB*PX/40,0.)); mv=q.plastic_mv_this_arm.to_numpy(); L=t>=LT; med=np.median(mv[L]); fb=np.linspace(0,8*med,FINE+1); qs=np.quantile(mv[L],[.03,.1,.2,.35,.5,.65,.78,.87,.93,.965,.985,.995]); B=np.r_[qs,qs[-1]*1.4]; B=B[2:] if TB==1 else B[:-3] if TB==2 else B
            hh=lambda m,wt:np.histogram(mv[m],B,weights=wt[m])[0]; Lf=np.histogram(mv[L],fb,weights=w[L])[0]; cum=np.r_[0,Lf.cumsum()]; late=lambda gn:np.diff(np.interp(B/gn,fb,cum)); eL=np.sqrt(hh(L,w*w))
            y=np.histogram(t,E,weights=w)[0]; v=np.histogram(t,E,weights=w*w)[0]; u=E[:-1]>=LT; A=np.c_[X(E[:-1],E[1:]),np.diff(E)]; C=np.linalg.inv((A[u].T/v[u])@A[u]); p=C@(A[u].T/v[u])@y[u]; totL=y[u].sum(); nom=lambda lo,hi:(p@np.r_[X(lo,hi),hi-lo])/totL; en=lambda lo,hi:(np.r_[X(lo,hi),hi-lo]@C@np.r_[X(lo,hi),hi-lo])**.5/(p@np.r_[X(lo,hi),hi-lo])
            m=(t>=T1)&(t<T2_); S0=hh(m,w)-nom(T1,T2_)*late(1.); S0=np.clip(S0,0,None); S0/=S0.sum()
            for lo,hi in CB:
                m=(t>=lo)&(t<hi); Y=hh(m,w); ev=np.sqrt(hh(m,w*w)+(nom(lo,hi)*eL)**2)
                def f(gn,full=False):
                    M=np.c_[nom(lo,hi)*late(gn),S0*Y.sum()]/ev[:,None]; Ci=np.linalg.inv(M.T@M); b=Ci@M.T@(Y/ev); r=((Y/ev-M@b)**2).sum(); return (r,b,Ci) if full else r
                GS=np.linspace(.97,1.02,51); FS[a,cl,h,lo,hi]=[(z,)+(lambda r,b,Ci:(r,b[0],Ci[0,0]**.5))(*f(z,True)) for z in GS]
                r0,b0,C0=f(1.,True); s=minimize_scalar(f,bounds=(.96,1.04),method='bounded'); r1,b1,C1=f(s.x,True); gs=np.linspace(s.x-.02,s.x+.02,21); ch=np.array([f(z) for z in gs]); k=np.polyfit(gs-s.x,ch,2)[0]; eg=1/np.sqrt(max(k,1)); da=(f(s.x+.002,True)[1][0]-f(s.x-.002,True)[1][0])/.004
                O.append(dict(arm=a,cls=cl,half=h,lo=lo,hi=hi,a_g1=b0[0],e_g1=C0[0,0]**.5,chi_g1=r0,g=s.x,eg=eg,a=b1[0],e=np.hypot(C1[0,0]**.5,da*eg),chi=r1,cshare=b1[1],ndf=len(Y)-3,e_nom=en(lo,hi),tot=Y.sum()/(nom(lo,hi)*late(1.).sum())))
O=pd.DataFrame(O); O.to_csv(f'b12part{TG}.csv',index=False); pd.set_option('display.width',220); print(O.round(4).to_string())

# joint: one gain and one 12B factor per arm for 14-34 ms (captures free per bin)
J=[]
for (a,cl,h) in sorted({k[:3] for k in FS}):
    for rng,ks in (('14-34',CB[1:]),('16-34',CB[2:]),('14-25',CB[1:4])):
        Z=np.array([FS[a,cl,h,lo,hi] for lo,hi in ks]); gs=Z[0,:,0]; W=1/Z[:,:,3]**2; am=(Z[:,:,2]*W).sum(0)/W.sum(0); ch=Z[:,:,1].sum(0)+(W*(Z[:,:,2]-am)**2).sum(0); i=int(ch.argmin()); i=min(max(i,3),len(gs)-4); k=np.polyfit(gs[i-3:i+4]-gs[i],ch[i-3:i+4],2); eg=k[0]**-.5; g0=gs[i]-k[1]/2/k[0]; a0=np.interp(g0,gs,am); sl=(am[i+1]-am[i-1])/(gs[i+1]-gs[i-1]); n=len(ks)*{0:12,1:10,2:9}[TB]-len(ks)-2; J.append(dict(arm=a,cls=cl,half=h,range=rng,g=g0,eg=eg,a=a0,e=np.hypot(W.sum(0)[i]**-.5,sl*eg),chi=ch.min(),ndf=n))
J=pd.DataFrame(J); J.to_csv(f'b12joint{TG}.csv',index=False); print(J.round(4).to_string())
for h in ('all','even','odd'):
    q=J[(J.cls=='both')&(J.half==h)&(J.range=='14-34')]; e=q.e*np.sqrt(np.maximum(1,q.chi/q.ndf)); w=1/e**2; print(h,'A+C a = %.4f +- %.4f, chi2 %.2f / 1'%((q.a*w).sum()/w.sum(),w.sum()**-.5,(w*(q.a-(q.a*w).sum()/w.sum())**2).sum()))
