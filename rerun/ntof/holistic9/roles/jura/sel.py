# own selection of A-C lines from the slim track table (all gated A and C tracks of the same trigger), loose; keeps multiplicity
import pandas as pd,numpy as np
t=pd.read_parquet('../scout9/tr.parquet',columns=['tag','run','subrun','arm','event_id','track_id','x_local','y_local','tanx','tany','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_total','path_len_mm','point_like','corner_fake','low_charge','t_wall','t_since_flash_ns','ntof_run','x_n_strips','y_n_strips'])
R=pd.read_csv('../scout9/cos_tags2.csv').set_index('tag'); t['tag']=t.tag.astype(str); 
print(t.p0_z[t.arm=='A'].describe()[['mean','std']].to_dict())
n=t.groupby(['tag','event_id']).size().rename('ntr')
t=t[t.arm.isin(['A','C'])]; m=t[t.arm=='A'].merge(t[t.arm=='C'],on=['tag','event_id'],suffixes=('_a','_c'))
L=m.p0_z_a-m.p0_z_c; m['sx']=(m.p0_x_a-m.p0_x_c)/L; m['sy']=(m.p0_y_a-m.p0_y_c)/L
for k in 'ac': m['rx'+k]=m['d_x_'+k]/m['d_z_'+k]-m.sx; m['ry'+k]=m['d_y_'+k]/m['d_z_'+k]-m.sy
m=m[(m[['rxa','rya','rxc','ryc']].abs()<.2).all(axis=1)].copy(); m['cos']=m.tag.isin(R.index[R.clean]); m['cosall']=m.tag.isin(R.index)
m=m.merge(n,left_on=['tag','event_id'],right_index=True); s=np.sign(m.sy); m['az']=np.degrees(np.arctan2(s,m.sx*s))%360; m['el']=np.degrees(np.arctan(m.sy.abs()/np.hypot(1,m.sx)))
m=m.drop(columns=['arm_a','arm_c','run_c','subrun_c']); m.to_parquet('ac.parquet'); print(len(m),m.cos.sum(),m.cosall.sum())
c=m[m.cos]; print(c.groupby('ntr').size().head(8).to_dict())
r=c[['rxa','rya','rxc','ryc']]; print(r.abs().quantile([.5,.68,.9,.95]).to_string())
w=(r.abs().max(axis=1))
b=[0,2,4,6,8,10,12,15,20,26]
for lab,q in(('<.05',w<.05),('.05-.1',(w>.05)&(w<.1)),('.1-.2',w>.1),('<.025',w<.025),('<.05 single',(w<.05)&(c.ntr==2))):
    print(lab,q.sum()); 
    for s0,z in(('E',c.az<180),('W',c.az>180)): print('  ',s0,np.histogram(c.el[q&z],b)[0])
c=c[w<.05]; print('map E: rows az mirror of W')
E=np.histogram2d(c.az[c.az<180],c.el[c.az<180],[[60,75,85,95,105,120],b])[0].astype(int); W=np.histogram2d(c.az[c.az>180],c.el[c.az>180],[[240,255,265,275,285,300],b])[0].astype(int)
print(E);print(W);print(np.round(W/E,2))
