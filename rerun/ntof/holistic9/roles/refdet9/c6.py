import os,sys; os.chdir('cb'); sys.path.insert(0,'.')
from cm import *
d=el('C',late=25e6); d=d[(d.y_local>-125)&(d.y_local<60)]; c=np.median(d.u[(d.x_local<0)&(d.x_local>-90)]); d['r']=d.u-c; ref=d[d.x_local.between(-60,-10)]; n0=len(ref)/50
for lo,hi in ((-60,-10),(8,14),(14,20),(20,24),(24,30),(30,38),(38,44),(44,50),(56,95)):
    z=d[d.x_local.between(lo,hi)]; h=np.histogram(z.r,[-60,-40,-20,-10,0,10,20,40,60])[0]; print(lo,hi,'density %.2f'%(len(z)/(hi-lo)/n0),'median %.1f'%z.r[z.r.abs()<60].median(),'width68 %.1f'%r68(z.r[z.r.abs()<60]),'density of core |r|<10 %.2f, of tails 20-60 %.2f'%((z.r.abs()<10).sum()/(hi-lo)/((ref.r.abs()<10).sum()/50),z.r.abs().between(20,60).sum()/(hi-lo)/(ref.r.abs().between(20,60).sum()/50)),(h/h.sum()).round(2))
