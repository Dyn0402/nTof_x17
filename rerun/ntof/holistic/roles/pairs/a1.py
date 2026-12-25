from lib import *
import glob
d=load(['drift_len_mm','chi2dof_x'],arms='ABCD',lo=5); print(len(d), d.tag.nunique()); g=d.groupby(['run','subrun']).tag.nunique(); print('tags per subrun max',g.max())
print(d.groupby('arm').x_t0.describe(percentiles=[.01,.1,.5,.9,.99]).round(0)); print(d.groupby('arm').y_t0.describe(percentiles=[.01,.1,.5,.9,.99]).round(0))
for a in 'ABCD':
    e=d[d.arm==a]; n=e.groupby('ev').ms.agg(['size','first'])
    for lo,hi in ((5,8),(8,12),(12,16),(16,20),(20,25),(25,35),(35,50),(50,76),(25,76)):
        q=n[(n['first']>=lo)&(n['first']<hi)]; print(a,lo,hi,len(q),'2+: %d  %.3f +- %.3f %%'%((q['size']>=2).sum(),100*(q['size']>=2).mean(),100*(q['size']>=2).sum()**.5/len(q)))
c=load([],arms='ABCD',cosmic=True)
for a in 'ABCD':
    n=c[c.arm==a].groupby('ev').size(); print('cosmic',a,len(n),'2+ %d %.3f'%((n>=2).sum(),100*(n>=2).mean()))
