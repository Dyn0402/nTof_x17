from cross import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(10,8))
for i,arm in enumerate('AC'):
    fs=[f for f in glob.glob(f'outg/*_{arm}.parquet') if 'cand' not in f and 'spl' not in f]
    if not fs: continue
    b=prep(pd.concat([pd.read_parquet(f) for f in fs]),arm); print(arm,len(b),b[['x_ok','y_ok','x_slope_reliable','y_slope_reliable','x_quality_ok','y_quality_ok']].mean().round(2).to_dict(),b[['x_n_strips','y_n_strips','x_q_sum','y_q_sum','x_t0','y_t0','x_q_uend','y_q_uend']].median().round(1).to_dict())
    for k,vw in enumerate('yx'):
        s=sel(b,vw); a=b[b[vw+'_ok'].astype(bool)]; x=ax[i,k]; x.plot(a[f'{vw}_local'],-a[f'tan{vw}'],'.',c='.75'); x.plot(s[f'{vw}_local'],-s[f'tan{vw}'],'.'); x.set(title=f'{arm} {vw} {len(s)}/{len(b)}',xlim=(-205,205),ylim=(-1.1,1.1))
        for ys,c in((-45,'C1'),(-260,'C3')) if vw=='y' else((-10,'C1'),): x.plot([-200,200],[(ys*1.-v)*(1)/239.4*-1*-1 for v in(-200,200)],c=c,lw=.8)
plt.savefig('look2.png',dpi=70)
