"""tflash.py -- the stored flash time per (tree, channel, bunch), recovered exactly from the slim ROOT (tof - t_since_flash), and its effect on hit timing"""
from common import *; import pandas as pd,numpy as np,uproot
pd.set_option('display.width',220)
run,sub=sys.argv[1:3]; fs=[f for f in glob.glob(f'/media/ucla/work/claude-jobs/bcad1a92/runs/{run}/{sub}/ntof_hits/*.root')+glob.glob(f'/media/dylan/data/x17/beam_july/analysis/slim_dev/{run}_{sub}/**/*.root',recursive=True)]
print(fs); f=uproot.open(fs[0]); e=f['events'].arrays(library='pd').set_index('eventId'); b=f['bunches'].arrays(library='pd').set_index('bunch')
h=f['hits'].arrays(['eventId','det','detn','tof','dt_ns','amp','is_control'],library='pd'); h=h[(h.det<8)]
K=h.eventId.map(e.t_pred_ns).values+h.is_control.values*1e5; h['bunch']=h.eventId.map(e.bunch).values; corr=0
c='corr_ns'; h['tfl']=h.tof-(K+h.dt_ns)
g=h.groupby(['bunch','det','detn']).tfl.agg(['median','min','max','size']); print('spread inside (bunch,tree,ch): max-min quantiles',(g['max']-g['min']).quantile([.5,.9,.99]).values)
m=g['median'].reset_index(); m['E']=m.bunch.map(b.intensity_e10); m['ded']=m.E>600
p=m.pivot_table(index='bunch',columns=['det','detn'],values='median'); ded=(b.intensity_e10.reindex(p.index)>600).values
print('median tflash per channel ded / par'); print(p[ded].median().round(1).to_numpy().reshape(-1)[:40]); print(p[~ded].median().round(1).to_numpy())
r=p.sub(p.median(axis=1),axis=0); r=r-r.median(); s=lambda x:1.48*np.nanmedian(np.abs(x-np.nanmedian(x,0)),0); print('sigma ch rel to bunch median ded',s(r[ded].values).round(1)); print('par',s(r[~ded].values).round(1))
# does the hit time of large triggered hits follow it?
L=h[(h.is_control==0)&(h.dt_ns.abs()<80)&(h.amp*.0306>np.where(h.det<4,15,90))]
q=L.groupby(['bunch','det','detn']).dt_ns.agg(['median','size']); q=q[q['size']>=5]; q['tf']=r.stack(['det','detn'],future_stack=True).reindex(q.index); q=q.dropna(); q['d']=q['median']-q.groupby(['det','detn'])['median'].transform('median')
print('corr',q[['d','tf']].corr().iloc[0,1],'slope',np.polyfit(q.tf,q.d,1)); 
x=pd.cut(q.tf,[-60,-20,-12,-6,-2,2,6,12,20,60]); print(q.groupby(x,observed=True).d.agg(['median','size']))
print('sd of channel medians before/after removing tflash:',q.d.std(),(q.d+q.tf).std())
