"""models.py <case> <lo MeV> -- which change of the response makes the late spectrum fit? Per bar, normalisation free, outside share .186 (even carbon field). Variants: table; scale; b; scale+b; scale+c; scale+thickness-like t is the same as scale here. Fit on even runs, chi2 of the same parameters on odd runs (norm free). -> models_<case>_<lo>.csv"""
from sl import *; from scipy.optimize import minimize
import sys; CASE=sys.argv[1] if len(sys.argv)>1 else "drawn"; LO=float(sys.argv[2]) if len(sys.argv)>2 else 3.3; WN=sys.argv[3] if len(sys.argv)>3 else 'field'; SH=float(sys.argv[4]) if len(sys.argv)>4 else .186
S.P=NEW; T0={b:NEW.loc[b,['k','c','a','b']].to_numpy(float) for b in BARS}; ROW={(t,b):srow(t,b) for t in[CASE]+list(W0[WN]) for b in BARS}
hwo=sum(W0[WN][t]*(resp(*ROW[t,b][:2],*T0[b])>=EDG[b]).sum()/ROW[t,b][2] for b in BARS for t in W0[WN]); DN={(b,h):dsel(b,h) for b in BARS for h in(0,1)}
FO={h:SH*sum((len(d[d>=EDG[b]])-f*len(c[c>=EDG[b]]))/q/TF() for b in BARS for d,c,f,q in[DN[b,h]])/hwo for h in(0,1)}
def chi2(p,b,h,full=False):
    if p[3]<0 or p[2]<=0 or p[0]<=0 or not -.04<p[1]<.2: return 1e9
    ed=np.exp(np.linspace(np.log(S.plastic_mV(LO,b)),np.log(S.plastic_mV(10.,b)),23)); d,c,f,q=DN[b,h]; hd,hc=np.histogram(d,ed)[0],np.histogram(c,ed)[0]; s=q*TF(); m=np.histogram(resp(*ROW[CASE,b][:2],*p),ed)[0]; n=ROW[CASE,b][2]; o=FO[h]*sum(W0[WN][t]*np.histogram(resp(*ROW[t,b][:2],*p),ed)[0]/ROW[t,b][2] for t in W0[WN])*s
    y=hd-f*hc-o; M=m/n*s; N=700.
    for _ in range(3): v=np.maximum(hd,4)+f*f*np.maximum(hc,1)+(N*s/n)**2*m*KW+(.1*o)**2; N=(y*M/v).sum()/(M*M/v).sum()
    x2=((y-N*M)**2/v).sum(); return (x2,N,ed,y,v,N*M,o) if full else x2
V=dict(table=lambda q,t:t,scale=lambda q,t:(t[0]*q[0],t[1],t[2],t[3]),b=lambda q,t:(t[0],t[1],t[2],abs(q[0]-1+t[3])),scale_b=lambda q,t:(t[0]*q[0],t[1],t[2],abs(q[1]-1+t[3])),scale_c=lambda q,t:(t[0]*q[0],t[1]+q[1]-1,t[2],t[3]),scale_c_b=lambda q,t:(t[0]*q[0],t[1]+q[1]-1,t[2],abs(q[2]-1+t[3])))
if __name__=='__main__':
    R=[]
    for b in BARS:
        for vn,g in V.items():
            n=dict(table=0,scale=1,b=1,scale_b=2,scale_c=2,scale_c_b=3)[vn]
            for h in(0,1):
                if n==0: p=T0[b]
                else:
                    best=None
                    for s0 in([1.]*n,[1.]+[.94]*(n-1) if vn!='scale' else [.97],[.93]*n if vn=='b' else [1.02]+[.97]*(n-1)):
                        r=minimize(lambda q:chi2(g(q,T0[b]),b,h),s0,method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.1,maxiter=300,initial_simplex=[s0]+[[s0[j]+(.03 if j==i else 0) for j in range(n)] for i in range(n)])); best=r if best is None or r.fun<best.fun else best
                    p=g(best.x,T0[b])
                x,N=chi2(p,b,h,True)[:2]; x1,N1=chi2(p,b,1-h,True)[:2]; R.append(dict(bar=b,model=vn,fit=h,npar=n,chi2=x,N=N,chi2_other=x1,N_other=N1,k=p[0],c=p[1],a=p[2],b=p[3],s4=S.plastic_mV(4,b)and (resp(np.array([4.]),np.array([0.]),p[0],p[1],1e-3,0)/resp(np.array([4.]),np.array([0.]),T0[b][0],T0[b][1],1e-3,0))[0],res4=np.sqrt(p[2]**2/4.05+p[3]**2),res4_0=np.sqrt(T0[b][2]**2/4.05+T0[b][3]**2)))
    R=pd.DataFrame(R); R.to_csv(f'models_{CASE}_{LO:g}_{WN}_{SH:g}.csv',index=False); print(CASE,LO,WN,SH,'22 bins per bar'); print(R.groupby(['model','fit'],sort=False)[['chi2','chi2_other']].sum().round(1).unstack().to_string())
    for h in(0,1): print('fit half',h); print(R[(R.fit==h)].pivot(index='bar',columns='model',values='chi2')[list(V)].round(0).to_string())
    x=R[R.model=='scale_b']; print(x.pivot(index='bar',columns='fit',values=['s4','res4','res4_0','b','N']).round(3).to_string())
