from t6 import *
w['ru']=w.tu-w.su; w['rv']=w.tv-w.sv; 
# model: measured slope from c2 : recompute from smeared h2,c2 is indirect -> use c2,h2 residuals in mm / distance
B=np.array([0,.03,.06,.1,.15,.2,.25,.3,.4,.5,.8]); w['chord']=np.maximum(w.su.abs(),w.sv.abs()); m['chord']=np.maximum(m.su.abs(),m.sv.abs())
m['ru']=m.tmu-m.su; m['rv']=m.tmv-m.sv
if __name__=='__main__':
    for l in ('A','C','D','B'):
        for v in ('ru','rv'):
            f=lambda q:(q.c1.abs()<20)&(q.a2l==l)&(q.chord<.45); d=np.histogram(w[v][f(w)].abs(),B)[0]; a=np.histogram(m[v][f(m)].abs(),B,weights=m.w[f(m)])[0]; print(l,v,'data',d.tolist(),'model',a.round(1).tolist(),'rms>.2: %d on %.1f; sum %d on %.1f'%(d[5:].sum(),a[5:].sum(),d.sum(),a.sum()))
        f=lambda q:(q.c1.abs()<20)&(q.a2l==l)&(q.chord<.45); g=lambda q,W:np.histogram2d(q.ru[f(q)].abs(),q.rv[f(q)].abs(),[[0,.1,.2,2]]*2,weights=W[f(q)])[0]; print(' 2D ru x rv bins 0,.1,.2: data',g(w,w.dl*0+1).astype(int).tolist(),'model',g(m,m.w).round(1).tolist())
    f=(w.c1.abs()<20)&(w.chord<.45); w['bad']=np.maximum(w.ru.abs(),w.rv.abs()); w['cl']=pd.cut(w.bad,[0,.1,.2,.8],labels=['good','mid','far']); z=w[f]
    for c in ('mv2','ends','q_rel2','q_total2','drift_len_mm2','x_n_strips2','y_n_strips2','chi2dof_x2','t_arr_err_ns2','dl','ms'): print(c); print(z.astype({c:float}).groupby(['a2l','cl'],observed=True)[c].quantile([.25,.5,.75]).unstack().unstack().round(2).to_string())
    print(z.groupby(['a2l','cl'],observed=True).size().unstack())
