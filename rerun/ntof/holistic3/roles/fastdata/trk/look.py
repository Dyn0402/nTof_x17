from cross import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,4,figsize=(15,7.5))
for i,arm in enumerate('AC'):
    c=prep(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'/media/ucla/work/ntof_pass2/stage2/run_79/stat090_0000/{arm}/*_{arm}.parquet'))[:2]]),arm)
    b=prep(pd.concat([pd.read_parquet(f) for f in glob.glob(f'outg/*_{arm}.parquet')]),arm)
    for j,(d,n) in enumerate(((b,'B4C'),(c.head(4000),'3He'))):
        for k,vw in enumerate('yx'):
            s=sel(d,vw); a=d[d[vw+'_ok'].astype(bool)]; x=ax[i,2*j+k]; x.plot(a[f'{vw}_local'],-a[f'tan{vw}'],'.',ms=2,c='.75'); x.plot(s[f'{vw}_local'],-s[f'tan{vw}'],'.',ms=4); x.set(title=f'{n} {arm} {vw} n={len(s)}/{len(d)}',xlim=(-205,205),ylim=(-1.1,1.1),xlabel=f'{vw} strip (mm)',ylabel='-tan')
    print(arm,len(b),b[['x_ok','y_ok','spark','x_slope_reliable','y_slope_reliable','x_quality_ok','y_quality_ok']].mean().round(2).to_dict()); print(b[['x_n_strips','y_n_strips','x_q_sum','y_q_sum','x_t0','y_t0','x_q_uend','y_q_uend','x_n_flagged_strips','y_n_flagged_strips','n_hits']].describe(percentiles=[.25,.5,.75]).round(1).to_string()); print('3He',c[['x_n_strips','y_n_strips','x_q_sum','y_q_sum','x_t0','y_t0','x_q_uend','y_q_uend']].median().round(1).to_dict())
    print('time of events',np.histogram(b.merge(pd.read_parquet('times_40_scint_dr800_A545_00_00.parquet')[['event_id','t_ms']],on='event_id').t_ms,[0,1,5,8,12,16,20,30])[0])
plt.tight_layout(); plt.savefig('look.png',dpi=80)
