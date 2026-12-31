"""cg.py -- by chance: how often does the grazing cut fire? Turn line 1 about the vertical / mirror heights, 150-350 mm sample."""
import pandas as pd,numpy as np
d=pd.read_parquet('in.parquet'); print([c for c in d if c.startswith(('gx','gy','gt','miss'))]); d=d[~d.pair.isin(['AC','BD'])&d.good&d.tok].sort_values('mv2',ascending=False).drop_duplicates(['f','pid'])
z=d[(d.doca<20)&((d.Vy+35).abs()<45)&d.vax.between(150,350)]; cut=lambda q,dy=0:(((np.hypot(q.gx2,q.gy2+dy)<40)&(q.gt2.abs()>1.2))|((np.hypot(q.gx1,q.gy1+dy)<40)&(q.gt1.abs()>1.2)))
print(len(z),'cut',int((((z.miss2<40)&(z.gt2.abs()>1.2))|((z.miss1<40)&(z.gt1.abs()>1.2))).sum()),'hypot',int(cut(z).sum()),{dy:int(cut(z,dy).sum()) for dy in (-160,-120,-80,-60,60,80,120,160)})
for a,b in ((0,60),(60,150)): q=d[(d.doca<20)&((d.Vy+35).abs()<45)&d.vax.between(a,b)]; print(a,b,len(q),int(cut(q).sum()))
print('miss with the other track moved in height (chance rate):')
D=lambda i:z[['d_x'+i,'d_y'+i,'d_z'+i]].to_numpy(float); Pp=lambda i:z[['p0_x'+i,'p0_y'+i,'p0_z'+i]].to_numpy(float)
def ms(a,b,dy): u=D(a); u=u/np.linalg.norm(u,axis=1)[:,None]; w=Pp(b)+[0,dy,0]-Pp(a); return np.linalg.norm(np.cross(w,u),axis=1)
print('own miss2 vs column:',np.abs(ms('1','2',0)-z.miss2).median().round(2)); print({dy:int((((ms('1','2',dy)<40)&(z.gt2.abs()>1.2))|((ms('2','1',dy)<40)&(z.gt1.abs()>1.2))).sum()) for dy in (0,-160,-120,-100,-80,80,100,120,160)})
