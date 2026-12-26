"""chimap.py -- relative model error of the fit in each view, r = sqrt(chi2/dof - 1)/q_view (scaled to median 1), of late one-track events: which fixed quantities does it depend on? -> chimap.csv"""
from simsplit import *; from ratio2 import h68,cKDTree
def expl(v,keys,mn=8):   # share of the robust variance explained by the cell mean (unbiased: split halves)
    d=pd.DataFrame(dict(v=np.clip(v-np.median(v),-4*h68(v),4*h68(v)),h=np.arange(len(v))%2)); g=d.groupby([d.h]+[np.asarray(k) for k in keys]).v.agg(['mean','size']).unstack(0); g=g[(g['size'].min(axis=1)>=mn)]; w=g['size'].sum(axis=1); m0,m1=g['mean'][0],g['mean'][1]; mu=(w*(m0+m1)/2).sum()/w.sum(); return (w*(m0-mu)*(m1-mu)).sum()/w.sum()/d.v.var(),len(g)
G=.78; out=[]
for a in 'AC':
    e=load(a); e=e[(e.n==1)&(e.x_q_sum>0)&(e.y_q_sum>0)].reset_index(drop=True); m=np.maximum(abs(e.tanx),abs(e.tany))
    for p in 'yx':
        r=np.log(np.sqrt(np.maximum(e['chi2dof_'+p]-.8,.02))/e[p+'_q_sum']).to_numpy(); r=r-np.median(r); print(f'\n{a}{p} median sqrt(chi2/dof-.8)/q x 1000 = {1e3*np.median(np.sqrt(np.maximum(e["chi2dof_"+p]-.8,.02))/e[p+"_q_sum"]):.3f}  spread of the log {h68(r):.2f}')
        k=dict(run=[e.run.astype(str)],x_strip=[np.round(e.x_local/G)],y_strip=[np.round(e.y_local/G)],cell20=[np.floor(e.x_local/20),np.floor(e.y_local/20)],cell5=[np.floor(e.x_local/5),np.floor(e.y_local/5)],cell2=[np.floor(e.x_local/2),np.floor(e.y_local/2)],phase_x=[np.floor(e.x_local/G%1*12)],phase_y=[np.floor(e.y_local/G%1*12)],tan=[np.floor(e.tanx/.05),np.floor(e.tany/.05)],charge=[pd.qcut(e.q_total,30,labels=False)])
        for n,z in k.items(): x,c=expl(r,z); out.append(dict(arm=a,view=p,by=n,cells=c,share=x))
        print('   explained [%]:',{o['by']:round(100*o['share'],1) for o in out[-len(k):]})
        for v in 'xy': g=pd.Series(r).groupby(pd.cut(e[v+'_local'],np.arange(-200,201,40)),observed=True).median(); print('   by',v,np.exp(g.values).round(2))
        t='tan'+p; g=pd.Series(r).groupby(pd.cut(abs(e[t]),[0,.05,.1,.15,.2,.3,.4,.5]),observed=True).median(); print('   by |tan| of the view',np.exp(g.values).round(2),' charge',np.exp(pd.Series(r).groupby(pd.qcut(e[p+'_q_sum'],8)).median().values).round(2))
pd.DataFrame(out).to_csv(O+'chimap.csv',index=False)
