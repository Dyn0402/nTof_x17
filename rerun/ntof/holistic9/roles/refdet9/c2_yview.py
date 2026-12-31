"""slope tests: x and y views, sensitivity of each to a z displacement, by pointed height, by gate, by E; one place"""
import sys,os; os.chdir('cb'); sys.path.insert(0,'.')
from c1 import nohole,line
from b1 import *
def sl(z,p,q,u,n=''):
    c=np.median(cen(z[u].to_numpy(float))); m=np.median(z[u][abs(z[u]-z[u].median())<60]); C,ex,ey=line(z[p].to_numpy(float),z[q].to_numpy(float),(z[u]-m).to_numpy(float)); return C[1],ex,C[2],ey
S={}
rng=np.random.default_rng(5); SM_=sims(X)
for a in 'ACD':
    D=239.6 if a!='D' else 239.1; d=data(a); d=d[d.E.between(3,9)].copy(); q=model(SM_,a,'full',rng); q=q[q.E.between(3,9)].copy(); q['tr']=(q.x-q.s*np.sqrt(1+q.tx**2))/D
    d=nohole(d,a); q=nohole(q,a,True)
    d=d.rename(columns=dict(tanx='t',tany='ty')).assign(x=d.x_local,y=d.y_local); q=q.assign(t=q.tr,ty=q.tv)

    def test(name,kd,ks,view='x',dL=5.):
        o=[]
        for z in (d[kd(d)],q[ks(q)]):
            r=[]
            for l in (L[a],L[a]-dL):
                z=z.assign(u=z.x-l*z.t,v=z.y-l*z.ty); s=sl(z,'x','y','u' if view=='x' else 'v'); r.append((s[0],s[1]) if view=='x' else (s[2],s[3]))
            o.append(r)
        sens=(o[1][1][0]-o[1][0][0])/dL; df=o[0][0][0]-o[1][0][0]; e=np.hypot(o[0][0][1],2*o[1][0][1]); print(f'{a} {view} {name:22s} data {o[0][0][0]:.2f} sim {o[1][0][0]:.2f} diff {df:.2f}+-{e:.2f} | slope per mm {sens:.3f} -> source shift {df/sens*1:+.1f}+-{e/abs(sens):.1f} mm (+=farther)',flush=True)
    al=lambda z:np.ones(len(z),bool)
    test('all',al,al); test('all',al,al,'y')
    vv=lambda z:z.y-L[a]*z.ty
    hs=np.quantile(vv(d),[.1,.37,.63,.9])
    for i in range(3): k=(lambda i:lambda z:vv(z).between(hs[i],hs[i+1]))(i); test(f'height {hs[i]:.0f}..{hs[i+1]:.0f}',k,k)
    for n,k in (('|x|<50',lambda z:z.x.abs()<50),('x<0',lambda z:z.x<0),('x>0',lambda z:z.x>0),('|t|<.3',lambda z:z.t.abs()<.3)): test(n,k,k)
