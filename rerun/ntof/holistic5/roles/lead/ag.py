"""ag.py -- broad peak near 575 us: absolute size per 7e12 p for every target. Smooth cubic in ln t outside 380-760 us (fit 200-1500 us), sum of the excess inside; bands by amplitude, counters plastics / walls / liquids"""
import numpy as np,sys; D='/media/ucla/work/ntof_pass2/holistic3/flight/d/'
S={'none':['224345','224347','224353'],'Marex':['224355','224363','224367','224401'],'3He':['224570','224672']}
def get(rs,f,a0,a1):
    Y=0;q=0
    for r in rs:
        z=np.load(D+f'f_{r}.npz');q+=z['prot'].sum()/7e12
        for k in z.files:
            if k.startswith('H_'+f): Y=Y+z[k].sum(0)[:,a0:a1].sum(1)
    return Y,z['TE']/1e3,q
def exc(Y,TE,lo=200,hi=1500,g=(380,760),n=10,deg=4):
    t=np.sqrt(TE[1:]*TE[:-1]);i,j=np.searchsorted(t,[lo,hi]);m=(j-i)//n;v=Y[i:i+m*n].reshape(m,n).sum(1);T=np.exp(np.log(t[i:i+m*n]).reshape(m,n).mean(1));x=np.log(T/550);o=(T<g[0])|(T>g[1])
    # iterative Poisson fit of ln rate
    c=np.polyfit(x[o],np.log(v[o]),deg,w=np.sqrt(v[o]),cov='unscaled');p=c[0];b=np.exp(np.polyval(p,x));A=np.vander(x,deg+1)*b[:,None];s=A[~o].sum(0);chi=((v-b)[o]**2/b[o]).sum()/(o.sum()-deg-1)
    e=v-b; return e[~o].sum(),np.sqrt(v[~o].sum()+s@c[1]@s*max(1,chi)),b[~o].sum(),chi,T,v,b
if __name__=='__main__':
    for f in('PSS','WAL','LIQ'):
        for a0,a1,l in((4,13,'10-721 mV'),(4,6,'10-26'),(6,8,'26-67'),(8,13,'67-721')):
            for s,rs in S.items():
                Y,TE,q=get(rs,f,a0,a1)
                if np.size(Y)==1 or Y.sum()==0: continue
                e,d,b,c,*_=exc(Y,TE); print(f'{f} {l:10s} {s:6s} excess per pulse {e/q:8.3f} +- {d/q:.3f}  smooth {b/q:8.1f}  = {100*e/b:5.2f} %  side-band chi2/dof {c:.1f}')
