"""nob12.py -- curves WITHOUT any 12B: A1 A2 straight lines through the sources and the 2.2 MeV step (single fits of escale/stage1.csv); the other bars from the same gamma points (E <= 2 MeV) and the cosmic quantiles against A1+A2. Width from the tracks. -> resp_9_K.csv (read by closure.py as half 9)"""
import sys; sys.argv=['x','2','K']; from rfit import *
st=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); R=pd.read_csv('resp_2_K.csv').set_index('bar'); GS={'Cs 0.48':(.45,.03),'Y 0.70':(.7,.03),'Y 1.61':(1.6,.02),'H 1.99':(1.95,.02)}; k=lambda b:{n:st[(st.bar==b)&(st['sample']==n)].k.iloc[0] for n in GS}; PA={}
def g(q,b,ref):
    p=(q[0],q[1],q[2])
    if not(0<=q[1]<.6 and 1.5<q[2]<7. and q[0]>0): return 1e9
    return sum((float(f(E,p,'K'))/E/k(b)[n]-1)**2/s**2 for n,(E,s) in GS.items())+chi_c(p,dsel(b)[1]*GB[b],ref,'K')
O=[]
for b in BARS:
    if b[0]=='A': v=k(b); w=np.array([1/s**2 for _,s in GS.values()]); PA[b]=(1/((w/np.array(list(v.values()))).sum()/w.sum()),0.,6.); p=PA[b]; x=0.
    else:
        if b=='B1': ref=cosA(PA,'K')
        r=min((minimize(g,[k(b)['Y 1.61'],c0,l0],args=(b,ref),method='Nelder-Mead',options=dict(maxiter=600)) for c0 in(.03,.1) for l0 in(2.,3.5,5.)),key=lambda r:r.fun); p=tuple(r.x); x=r.fun
    d=R.loc[b]; O.append(dict(bar=b,k=p[0],c=p[1],L0=p[2],a=d.a,b=d.b,x=x,**{f'r{E}':float(f(E,p,'K')/f(E,(d.k,d.c,d.L0),'K')) for E in(1,2.2,3,4,5,6,7,8)}))
O=pd.DataFrame(O); O.to_csv('resp_9_K.csv',index=False); print(O.round(3).to_string()); print(O.mean(numeric_only=True).round(3).to_dict())
