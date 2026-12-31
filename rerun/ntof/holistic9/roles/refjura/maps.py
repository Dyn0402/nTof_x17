# efficiency by place (own tag and probe, beam-off): tag = track of the other chamber with |ty|>.15 pointing into the probe; probe = matching line. Also by slope.
from model import *
def tp():
    d=pd.read_parquet('off.parquet'); d['tag']=d.tag.astype(str); d=d[d.gated]; m=pd.read_parquet('lines.parquet'); o={}
    for t,p,k in(('C','A','c'),('A','C','a')):
        a=d[d.arm==t][['tag','event_id','track_id','p0_x','p0_y','p0_z','d_x','d_y','d_z','point_like','run']].copy(); a['tx']=a.d_x/a.d_z; a['ty']=a.d_y/a.d_z; z=239.6 if p=='A' else -239.6; a['xp']=a.p0_x+a.tx*(z-a.p0_z); a['yp']=a.p0_y+a.ty*(z-a.p0_z)
        q=m[['tag','event_id','track_id_'+k]].rename(columns={'track_id_'+k:'track_id'}); q['ok']=1.; a=a.merge(q,on=['tag','event_id','track_id'],how='left'); a['ok']=a.ok.fillna(0); o[p]=a
    return o
XC=dict(A=-16.35,C=17.3); G=np.arange(-200,201,20.)
if __name__=='__main__':
    o=tp(); M={}
    for p,a in o.items():
        s=a[a.ty.abs()>.15]; n=np.histogram2d(s.xp-XC[p],s.yp,[G,G])[0]; k=np.histogram2d(s.xp-XC[p],s.yp,[G,G],weights=s.ok)[0]; M[p]=np.where(n>8,k/np.maximum(n,1),0); f=a[((a.xp-XC[p]).abs()<150)&(a.yp.abs()<140)]
        print(p,'y profile',np.round([np.nanmean(M[p][3:17,j]) for j in range(20)],2)); print('  ty',f.groupby(pd.cut(f.ty.abs(),[0,.03,.06,.1,.15,.2,.3,.4,.5])).ok.mean().round(3).tolist())
    np.savez('maps.npz',**M)
