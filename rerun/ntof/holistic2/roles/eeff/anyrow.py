"""anyrow.py -- crossing electrons without a gated probe track: does stage 3 hold another row of the probe chamber near the prediction?  share by slice, randoms not subtracted"""
from lib import *; import cr3
cr3.RR=cr3.ratio(); d=pd.concat([cr3.load(40,150)]); d=d[d.P_on&d.tin&(((d.ms>4)&(d.ms<11))|((d.ms>16)&(d.ms<40)&(d.si%3==0)))]
O=[]
for si,g in d.groupby('si'):
    s=SUBS[si]; k=pq.read_table(f'/media/ucla/work/ntof_pass2/stage3_r4/tracks_{s}.parquet',columns=['event_id','arm','p0_x','p0_y','gated','gated_precut','in_acceptance','x_quality_ok','y_quality_ok','x_plausible','y_plausible','low_charge','x_slope_reliable','y_slope_reliable','censored_window','x_isochronous','y_isochronous','tan_sane'],filters=[('arm','in',['A','C'])]).to_pandas()
    for c in k.columns[4:]: k[c]=k[c].astype('boolean').fillna(False).astype(bool)
    m=g.merge(k,left_on=['ev','probe'],right_on=['event_id','arm'],how='left',suffixes=('','_k')); m['r']=np.hypot(m.p0_x_k-m.mx,m.p0_y_k-m.my); m['near']=m.r<150
    for c in k.columns[4:]: m[c]=m[c].astype('boolean').fillna(False).astype(bool)
    m=m.sort_values(['ev','probe','tid','near','gated'],ascending=[True,True,True,False,False]).drop_duplicates(['ev','probe','tid']); O.append(m)
m=pd.concat(O); m['sl']=np.where(m.ms>16,'late',np.where(m.ms<8,'4-8','8-11'))
for (p,c,sl),g in m.groupby(['probe','ded','sl']):
    n=len(g); q=g[~g.hit]; w=q[q.near]; print(p,'ded' if c else 'par',sl,n,'gated %.3f'%g.hit.mean(),'lost: no row %.3f'%((~q.near).sum()/n),'row not gated %.3f'%(len(w)/n),' of these: low_charge %.2f not in acc %.2f x_quality bad %.2f y_quality bad %.2f censored %.2f precut %.2f'%(w.low_charge.mean(),(~w.in_acceptance).mean(),(~w.x_quality_ok).mean(),(~w.y_quality_ok).mean(),w.censored_window.mean(),w.gated_precut.mean()))
