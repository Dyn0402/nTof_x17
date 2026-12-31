# direction check with the scintillator clock (1), and tag-and-probe efficiency of A and C for lines (2)
import pandas as pd,numpy as np
m=pd.read_parquet('ac.parquet'); r=pd.read_parquet('/home/dylan/PycharmProjects/nTof_x17/ntof_cosmics/results/y_orientation/ac149.parquet').dropna(subset=['tA','tC'])
q=m[m.run_a.astype(str)=='run_149'].copy(); q['sub']=q.subrun_a.astype(str); r=r[(r.dev1<15)&(r.dev2<15)]
j=q.merge(r,on=['sub','event_id']); j=j[((j.p0_y_a-j.yA).abs()<8)|((j.p0_y_a+j.yA).abs()<8)]; j['dt']=j.tA-j.tC; j['w']=j[['rxa','rya','rxc','ryc']].abs().max(axis=1)
k=j[(j.dt.abs()<8)&(j.w<.1)]; o=np.median(k.dt[k.sy>.1])/2+np.median(k.dt[k.sy<-.1])/2; print('joined',len(j),'offset %.2f'%o)
for lo,hi in((0,.05),(.05,.15),(.15,.3),(.3,.6)):
    for s in(1,-1):
        z=k[(k.sy*s>lo)&(k.sy*s<hi)]; print('sy',s*lo,s*hi,len(z),np.round(np.sort(z.dt.values-o),1))
# tag and probe
t=pd.read_parquet('../scout9/tr.parquet',columns=['tag','arm','event_id','track_id','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','point_like','low_charge'])
R=pd.read_csv('../scout9/cos_tags2.csv').set_index('tag'); t['tag']=t.tag.astype(str); t=t[t.tag.isin(R.index[R.clean])&t.arm.isin(['A','C'])]; m=m[m.cos]; m['w']=m[['rxa','rya','rxc','ryc']].abs().max(axis=1)
out={}
for tag,pr,zp in(('C','A',239.6),('A','C',-239.6)):
    a=t[t.arm==tag].copy(); a['sx']=a.d_x/a.d_z; a['sy']=a.d_y/a.d_z; a['xp']=a.p0_x+a.sx*(zp-a.p0_z); a['yp']=a.p0_y+a.sy*(zp-a.p0_z)
    key='track_id_'+tag.lower(); f=m[m.w<.05][['tag','event_id',key]].drop_duplicates().rename(columns={key:'track_id'}); f['ok']=1; a=a.merge(f,on=['tag','event_id','track_id'],how='left'); a['ok']=a.ok.fillna(0)
    xc=-16.35 if pr=='A' else 17.3; g=a[((a.xp-xc).abs()<150)&(a.yp.abs()<140)]
    print(tag,'->',pr,'tags',len(g),'eff %.3f'%g.ok.mean()); print(' by sy ',g.groupby(pd.cut(g.sy,[-.5,-.4,-.3,-.2,-.15,-.1,-.05,0,.05,.1,.15,.2,.3,.4,.5]),observed=True).ok.agg(['mean','size']).round(3).T.to_string()); print(' by |sx|',g.groupby(pd.cut(g.sx.abs(),[0,.05,.1,.2,.3,.4,.5]),observed=True).ok.mean().round(3).to_dict())
    a[['xp','yp','sx','sy','ok']].to_parquet(f'tp_{pr}.parquet')
    print(' by y',a[(a.xp-xc).abs()<150].groupby(pd.cut(a.yp,np.arange(-200,201,40)),observed=True).ok.mean().round(3).tolist())
