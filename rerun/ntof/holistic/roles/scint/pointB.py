"""Chamber B: top/bottom order of the wall ends from positions only (straight line capsule -> v). """
import pandas as pd,numpy as np
G=pd.read_csv('/media/ucla/work/ntof_pass2/ana/scint_stack/geometry.csv').drop_duplicates('arm').set_index('arm')
t=pd.concat([pd.read_parquet(f'/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/stack_run_{r}.parquet',columns=['arm','n_trk','t_since_flash_ns','u_mm','v_mm','hw_A','hw_B','hw_C','hw_D']+[f'w{i}_{q}_on' for i in range(1,9) for q in('amp','dt')]) for r in (116,118,145,156)])
for a,cu in zip('ABCD',(-9.3,-3.45,9.3,3.45)):
    d=t[(t.arm==a)&(t.n_trk==1)&(t.t_since_flash_ns>25e6)&t['hw_'+a]]; g=G.loc[a]; uw=d.u_mm+g.L_wall*(d.u_mm-cu)/g.w_strip; vw=(d.v_mm+g.L_wall*(d.v_mm+31.3)/g.w_strip).to_numpy(); pg=np.digitize(uw,[-225,-125,-25,75,175])-1; S=np.stack([d[f'w{2*i+1}_amp_on'].fillna(0)+d[f'w{2*i+2}_amp_on'].fillna(0) for i in range(4)],1); fg=S.argmax(1); M=pd.crosstab(pg[(pg>=0)&(pg<4)],fg[(pg>=0)&(pg<4)],normalize='index').round(3).to_numpy(); print(a,len(d),'group confusion (capsule line)',M.tolist())
    for i in range(4):
        q=(fg==i)&(np.abs(vw)<180); lr=np.log(d[f'w{2*i+1}_amp_on']/d[f'w{2*i+2}_amp_on']).to_numpy()[q]; dt=(d[f'w{2*i+1}_dt_on']-d[f'w{2*i+2}_dt_on']).to_numpy()[q]; v=vw[q]; k=np.isfinite(lr); print('  g',i+1,k.sum(),'dln/dv per m %.2f'%np.polyfit(v[k],lr[k],1)[0]*1,'ddt/dv ns/m %.1f'%np.polyfit(v[k],np.clip(dt[k],-25,25),1)[0],'spearman %.2f'%pd.Series(v[k]).corr(pd.Series(lr[k]),method='spearman'))
