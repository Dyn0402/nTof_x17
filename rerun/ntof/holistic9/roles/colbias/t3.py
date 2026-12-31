from cm import *
t=pd.read_parquet('../scout9/tr.parquet',columns=['run','arm','event_id','x_local','p0_x','p0_y','p0_z','d_x','d_y','d_z','tanx','t_since_flash_ns','trig_A','trig_C','trig_D'])
t=t[t.arm.isin(['A','C','D'])]; 
for a in 'ACD':
    d=t[t.arm==a]; print(a,d[['p0_x','p0_y','p0_z']].describe().loc[['min','50%','max']].round(1).to_dict()); s='p0_x' if a!='D' else 'p0_z'; q=d.iloc[:20000]; print('   p0 vs local',np.polyfit(q.x_local,q[s],1), 'slope sign',np.polyfit(q.tanx,(q.d_x/q.d_z) if a!='D' else q.d_z/q.d_x,1))
    d=d[(d.t_since_flash_ns>26e6)&d['trig_'+a].fillna(False).astype(bool)].copy()
    d['n']=d.groupby(['run','event_id']).event_id.transform('size') if 0 else 1
    d['u']=d.p0_x-d.d_x/d.d_z*(d.p0_z+10) if a!='D' else d.p0_z-d.d_z/d.d_x*(d.p0_x+15); d['S']=d[s]
    for c in(-13,): 
        k=d[(d.u-c).abs()<60] if a!='D' else d[(d.u+5).abs()<60]; g=k.groupby((k.S//10).astype(int)*10).u.agg(['median','size']); print(g[g['size']>2000].round(1).T.to_string())
