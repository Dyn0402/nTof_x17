"""shape.py -- test T1b: 12B part of none / B4C / pre relative to production, no-wall and wall class, own fits in 0.75 ms bins. Background shapes:
 P0 production captures; P1 x (t/10)^d; P2 x exp(a t + b t^2); H captures of 'pre' x tilt (other 3He run); F free function A t^-p exp(-t/q) without any production captures. Starts 4, 5.5, 7, 9 ms. Closure: 'pre' (truth 1) and, for F, production itself (truth 1). -> shape.csv"""
import numpy as np,contextlib,io,pandas as pd; from scipy.optimize import least_squares; from scipy.stats import chi2
with contextlib.redirect_stdout(io.StringIO()): exec(open('high.py').read().split('O=[]')[0])
six=[0,1,3,4,5,6]; O=[]
def hist(k,e,lo,hi,cls,g=1.):
    d,Q,nb=D[k]; m=d.bar.isin(six)&(d.E*g>lo)&(d.E*g<hi)&((d.gE<=.15) if cls=='no' else (d.gE>.15)); h=np.histogram(d.t[m],e)[0].astype(float); c=C.bar.isin(six)&(C.E>lo)&(C.E<hi)&((C.gE<=.15) if cls=='no' else (C.gE>.15)); return h,c.sum()/Lc*nb*np.diff(e)*1e-3,Q
for lo,hi in((3,9),(3,5),(5,7),(7,9),(9,11),(3,7)):
  for cls in('no','wall'):
    h,c,Q=hist('prod',np.array([42.,79.]),lo,hi,cls); B=(h-c)[0]/Q/ex(42,79); eB=h[0]**.5/(h-c)[0]
    for t0 in(4,5.5,7,9):
        e=np.linspace(t0,19.9,int((19.9-t0)/.75)+1); tm=.5*(e[1:]+e[:-1]); z=B*(np.exp(-e[:-1]/T)-np.exp(-e[1:]/T)); cap={}
        for s in('prod','pre'): h,c,Q=hist(s,e,lo,hi,cls); cap[s]=((h-c)/Q-z,h/Q**2)
        for k in('none','B4C','pre','prod'):
            y,c,Q=hist(k,e,lo,hi,cls); u=np.log(tm/10)
            sh={'P0':(lambda p:p[1]*cap['prod'][0],2,'prod'),'P1':(lambda p:p[1]*cap['prod'][0]*np.exp(p[2]*u),3,'prod'),'P2':(lambda p:p[1]*cap['prod'][0]*np.exp(p[2]*(tm-10)/10+p[3]*((tm-10)/10)**2),4,'prod'),'H1':(lambda p:p[1]*cap['pre'][0]*np.exp(p[2]*u),3,'pre'),
                'F':(lambda p:p[1]*(y/Q)[len(y)//2]*np.exp(p[2]*u+p[3]*(tm-10)/10),4,None)}
            for nm,(f,n,src) in sh.items():
                if src==k: continue
                def res(p): m=p[0]*z+f(p); V=np.maximum(m+c/Q,1/Q)/Q+((f(p)/np.maximum(cap[src][0],1e-12))**2*cap[src][1] if src else 0); return (y/Q-c/Q-m)/np.sqrt(V)
                r=least_squares(res,[.7,.5,-1. if nm=='F' else 0.,0.][:n]); cv=np.linalg.pinv(r.jac.T@r.jac); nd=len(y)-n; O.append(dict(band=f'{lo}-{hi}',cls=cls,t0=t0,set=k,shape=nm,x=r.x[0],e=np.hypot(cv[0,0]**.5,r.x[0]*eB),chi2=2*r.cost,ndf=nd,p=chi2.sf(2*r.cost,nd)))
O=pd.DataFrame(O); O.to_csv('shape.csv',index=False); O['v']=O.x.round(2).astype(str)+'+-'+O.e.round(2).astype(str)+np.where(O.p>.01,'','*')
pd.set_option('display.width',230)
for b in O.band.unique():
    for cl in('no','wall'): print('\n',b,cl,'(* p<.01)'); print(O[(O.band==b)&(O.cls==cl)].pivot(index=['set','shape'],columns='t0',values='v').to_string())
