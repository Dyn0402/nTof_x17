"""bbias.py -- (8) local biases of B's angle; two-chamber false-pair rate of B against A, C, D (late, 26-76 ms); per bunch class"""
from cm import *; import pandas as pd,numpy as np; pd.set_option('display.width',230); L=239.1
W=pd.read_parquet('cache/wall.parquet',columns=['arm','x_local','y_local','tx','ty','b_quality','b_clean','b_v_sd','b_v_state','b_since_recharge_s','t_since_flash_ns','run']); W=W[(W.t_since_flash_ns>26e6)&(W.tx.abs()<.5)&(W.ty.abs()<.5)]; W=W[(W.arm!='B')|(W.b_clean.fillna(False).astype(bool)&W.b_quality.isin(['I','II','III']))]
for a in 'ABC':
    d=W[W.arm==a].copy(); 
    for v,p in(('tx','x_local'),('ty','y_local')):
        sg=np.sign(np.corrcoef(d[v],d[p])[0,1]); k=d[p].abs()<140; c=np.polyfit(d[p][k],d[v][k],1)
        for _ in range(8): r=d[v]-np.polyval(c,d[p]); k=(r.abs()<.15)&(d[p].abs()<140); c=np.polyfit(d[p][k],d[v][k],1)
        r=d[v]-np.polyval(c,d[p]); g=r[r.abs()<.4].groupby([(d.x_local//40).astype(int),(d.y_local//40).astype(int)]).agg(['median','size']); g=g[g['size']>400]; e=1.25*r[r.abs()<.4].std()/g['size']**.5; tr=max(np.average(g['median']**2-e**2,weights=g['size']),0)**.5
        print(a,v,'slope*L %.3f'%(c[0]*L),'local bias rms %.4f (max %.3f, n cells %d)'%(tr,g['median'].abs().max(),len(g)), 'even-odd run corr', end=' '); h=[r[(d.run%2==q)&(r.abs()<.4)].groupby([(d.x_local//40).astype(int),(d.y_local//40).astype(int)]).agg(['median','size']) for q in(0,1)]; j=h[0].join(h[1],lsuffix='0',rsuffix='1'); j=j[(j.size0>200)&(j.size1>200)]; print(round(j[['median0','median1']].corr().iloc[0,1],2) if len(j)>4 else None)
B=W[W.arm=='B']; print('v_sd>3 or <2 s:',((B.b_v_sd>3)|(B.b_since_recharge_s<2)).mean(), 'v_sd > 3',(B.b_v_sd>3).mean(),B[B.b_v_sd>3].b_since_recharge_s.describe().to_dict())
# --- other-arm tracks per trigger
Q=pd.read_parquet(H2+'/bdrift/out/b_bunches.parquet',columns=['ntof_run','bunch','quality']).drop_duplicates(['ntof_run','bunch']); Q['quality']=Q.quality.astype(str); N={}; S=[]
for f in sorted(glob.glob('cache/b/run_*stat*.parquet')):
    k=os.path.basename(f)[:-8]; t=pd.read_parquet(TR+f'triggers_{k}.parquet',columns=['event_id','ntof_run','bunch','in_bunch','trig_arm','t_since_flash_ns','wall_A','wall_B','wall_C','wall_D']); t=t[t.in_bunch&(t.trig_arm>=0)&t.t_since_flash_ns.between(26e6,76e6)]; t=t.assign(ntof_run=t.ntof_run.astype(int),bunch=t.bunch.astype(int)).merge(Q,on=['ntof_run','bunch'],how='left')
    b=pd.read_parquet(f,columns=['event_id','gated','b_miss_mm']); b=b[b.gated.astype(bool)&(b.b_miss_mm.abs()<40)]; d=pd.read_parquet(f'cache/acd/{k}.parquet',columns=['event_id','arm','gated','low_charge','point_like','corner_fake','dca_source_mm']); d=d[d.gated.astype(bool)&~d.low_charge&~d.point_like&~d.corner_fake&(d.dca_source_mm<40)]
    has={'B':set(b.event_id),**{a:set(d.event_id[d.arm==a]) for a in 'ACD'}}; good=t.quality.isin(['I','II','III']).to_numpy()
    for i,ta in enumerate('ABCD'):
        m=(t.trig_arm==i).to_numpy(); 
        for a in 'ABCD':
            if a==ta: continue
            mm=m&good if 'B' in(a,ta) else m; e=t[mm]; h=e.event_id.isin(has[a]); ww=e[f'wall_{a}'].astype(bool); S.append((ta,a,len(e),int(h.sum()),int((h&ww).sum()),int(ww.sum())))
S=pd.DataFrame(S,columns='trig other n track track_wall wall'.split()).groupby(['trig','other']).sum(); S['track_per_1e4']=1e4*S.track/S.n; S['e']=1e4*S.track**.5/S.n; S['without_wall_1e4']=1e4*(S.track-S.track_wall)/S.n; S['e2']=1e4*(S.track-S.track_wall)**.5/S.n; S['with_wall_1e4']=1e4*S.track_wall/S.n; S['wall_1e4']=1e4*S.wall/S.n; print(S.round(2).to_string()); S.to_csv('b_other_arm.csv')
