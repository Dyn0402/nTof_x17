# single chamber efficiency against slope, in-beam 12-76 ms, tag = track of one chamber that misses the capsule, crosses the other chamber, AND both arms fired in the scintillators
import pandas as pd,numpy as np
d=pd.read_parquet('beam.parquet'); d['tag']=d.tag.astype(str); d['tx']=d.d_x/d.d_z; d['ty']=d.d_y/d.d_z; XC=dict(A=-16.35,C=17.3); R=[]
for t,p in(('C','A'),('A','C')):
    a=d[(d.arm==t)&d.gated&d.coinc_A&d.coinc_C&d.wall_A&d.wall_C].copy(); z=239.6 if p=='A' else -239.6
    a['xp']=a.p0_x+a.tx*(z-a.p0_z)-XC[p]; a['yp']=a.p0_y+a.ty*(z-a.p0_z); a['x0']=a.p0_x-a.tx*a.p0_z+12.2; a['y0']=a.p0_y-a.ty*a.p0_z+35
    # one tag track per event only
    a=a[(a.xp.abs()<140)&(a.yp.abs()<130)]; a=a[~a.duplicated(['tag','event_id'],keep=False)]
    b=d[(d.arm==p)][['tag','event_id','p0_x','p0_y','tx','ty','gated','x_n_strips','y_n_strips','point_like','x_quality_ok','y_quality_ok','gated_uncensored','in_acceptance']]; j=a[['tag','event_id','xp','yp','tx','ty','x0','y0','point_like']].reset_index(names='i').merge(b,on=['tag','event_id'],how='left',suffixes=('','_p'))
    near=((j.p0_x-XC[p]-j.xp).abs()<50)&((j.p0_y-j.yp).abs()<50); j['any']=near; j['g']=near&j.gated.fillna(False).astype(bool); j['gall']=j.gated.fillna(False).astype(bool)
    e=j.groupby('i')[['any','g','gall']].max(); a=a.reset_index(names='i').set_index('i').join(e); a['probe']=p; R.append(a)
r=pd.concat(R); r.to_parquet('tpb.parquet'); B=[0,.03,.06,.1,.15,.2,.3,.4,.5]
for lab,k in(('far from capsule (x0>60)',r.x0.abs()>60),('x0 20-60',r.x0.abs().between(20,60)),('pointing at capsule',(r.x0.abs()<20)&(r.y0.abs()<45))):
    for p in 'AC':
        q=r[k&(r.probe==p)]; print(lab,'probe',p,'n',len(q),'gated near %.3f any near %.3f gated anywhere %.3f'%(q.g.mean(),q['any'].mean(),q.gall.mean()))
        for c in('ty','tx'):
            g=q.groupby(pd.cut(q[c].abs(),B),observed=False); print('   ',c,'gated',g.g.mean().round(2).tolist(),'any',g['any'].mean().round(2).tolist(),'n',g.size().tolist())
