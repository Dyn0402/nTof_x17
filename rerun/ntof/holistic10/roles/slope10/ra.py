import pandas as pd,numpy as np,glob; pd.set_option('display.width',220)
d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('rf_[0-9]*.parquet'))]).set_index('ix'); E=pd.read_parquet('ev2.parquet'); d=E.drop(columns=['x_t0','y_t0']).join(d,how='inner'); print(len(d),d.err.value_counts().to_dict())
V=[]
for p,t,c in (('x','tl','cl'),('y','th','ch')):
    q=d[d[p+'_chi'].notna()].copy(); s=(q[p+'_chi']/q[p+'_dof']).clip(lower=1); v=pd.DataFrame(dict(ix=q.index,kind=q.kind,arm=q.arm,off=q.off,view=p,r=q[t]-q[c],cd=s,dok=q[p+'_dchi']/s))
    for k in ('ch','mi','ze','zf'): v['D'+k]=((q[f'{p}_chi_{k}']-q[p+'_chi'])/s).to_numpy()
    V.append(v)
V=pd.concat(V,ignore_index=True); V['D1']=np.minimum(V.Dze,V.Dzf); V.to_parquet('V.parquet')
if __name__=='__main__':
    print('production refit reproduced within 1 %% of chi2: %.3f'%(V.dok.abs()<.05*1).mean())
    B=[0,.1,.2,.3,.5,2]
    for a in ('ACD','A','C','D'):
        for kd in ('second','single'):
            q=V[V.arm.isin(list(a))&(V.kind==kd)]; g=q.groupby(pd.cut(q.r.abs(),B)); print(a,kd); print(g.apply(lambda x:pd.Series(dict(n=len(x),med_caps=x.Dch.median(),med_mirror=x.Dmi.median(),caps_lt9=(x.Dch<9).mean(),caps_lt25=(x.Dch<25).mean(),mir_lt25=(x.Dmi<25).mean(),caps_better=(x.Dch<x.Dmi).mean(),d01_med=x.D1.median(),d01_lt9=(x.D1<9).mean(),neg=(x.Dch<-4).mean())),include_groups=False).round(2).to_string())
    w=V[V.r.abs()>.2]; tr=w.groupby(['ix','kind','arm']).Dch.max().reset_index(); print('tracks off in >= 1 view: best view chi2(capsule)-chi2(free) > 25:',tr.groupby(['kind','arm']).Dch.agg(n='size',real=lambda x:(x>25).mean(),weak=lambda x:(x<9).mean()).round(2).to_string())
