"""muons that point like capsule electrons: slope of the angle residual x lever against x; digitised electrons reco-true and selection"""
import sys,os; os.chdir('cb'); sys.path.insert(0,'.')
from lib import *
p=mup(); print('pairs',len(p)); L=D0
def ln(x,u,cut):
    k=abs(u-np.median(u))<cut; c=np.polyfit(x[k]/100,u[k],1); r=u[k]-np.polyval(c,x[k]/100); return c[0],r.std()/(x[k]/100).std()/np.sqrt(k.sum()),k.sum()
for a in 'AC':
  for v in 'xy':
    x=p[('x' if v=='x' else 'y')+'_local'+a].to_numpy(float); t=p['tan'+v+a].to_numpy(float); r=p['r'+v+a].to_numpy(float); s=p['s'+v+a].to_numpy(float); sg=np.sign(np.corrcoef(s,t)[0,1]); r=sg*r/1e3; tref=t-r; c=.0 if v=='x' else -31
    c={'A':5.4,'C':26.}[a] if v=='x' else -31
    y=p['y_local'+a].to_numpy(float); xl=p['x_local'+a].to_numpy(float); base=(abs(xl)<95)&(y>-125)&(y<60)&(~((xl>6)&(xl<56)) if a=='C' else True)&np.isfinite(r)&(abs(r)<.08)
    for w in (1e9,60,30):
        k=base&(abs(x-L[a]*tref-c)<w)
        if k.sum()<100: continue
        m,e,n=ln(x[k],-L[a]*r[k],25); print(a,v,'window',w,'n',n,f'slope of u from angle error {m:.2f}+-{e:.2f} mm/100mm',' vs tan: scale %.4f+-%.4f'%(lambda q:(q[0]/100,q[1]/100))(ln(tref[k]*100,r[k]*100,8)))
d=digi()
for a in 'AC':
    q=d[(d.arm==a)&(d.tanx.abs()<.5)&(d.x_local.abs()<95)&~((d.x_local>6)&(d.x_local<56)&(a=='C'))]; r=(q.tanx-q.tt)*-L[a]; m,e,n=ln(q.x_local.to_numpy(float),r.to_numpy(float),40); print(a,'digitised electrons reco-true slope %.2f+-%.2f n %d'%(m,e,n))
