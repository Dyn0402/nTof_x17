import pandas as pd,numpy as np,dat; pd.set_option('display.width',250); pd.set_option('display.max_columns',30); RB=[0,20,60,100,150,200,250,350]
def DC(P,D): n=np.cross(D,dat.AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-dat.CAP)*n).sum(1)
d=pd.read_parquet(dat.P+'pairs_beam.parquet'); d=d[~d.pair.isin(['AC','BD'])].reset_index(drop=True); a,b,c,V,o=dat.geom(d); d['doca2'],d['vax2'],d['vy2'],d['open2']=a,b,c,o; d[['Vx','Vy','Vz']]=V; d=dat.sel(d); d=d[d.use&d.inn&d.tok&(d.doca2<20)&(d.vy2.abs()<45)&(d.vax2<350)].drop_duplicates(['run','sub','pid'])
for i in '12': d['c'+i]=DC(d[[f'p0_{x}{i}' for x in 'xyz']].to_numpy(float),d[[f'd_{x}{i}' for x in 'xyz']].to_numpy(float))
R=pd.read_parquet('cls_mod.parquet'); C=pd.read_parquet('crs.parquet'); d['vax']=d.vax2; d['w']=1.; d['t']=d.arm1; d.to_parquet('dcls.parquet')
def cl(z,D):
    y=np.where(z.t.eq(z.pair.str[0]),z.pair.str[1],z.pair.str[0]); dd=np.where(z.t=='D',z.c1,z.c2); pp=np.where(z.t=='D',z.c2,z.c1); return np.select([(abs(dd)<=45)&(abs(pp)<=45),(abs(dd)>45)&(abs(pp)<=45),(abs(dd)<=45)&(abs(pp)>45)],['none','only D','only partner'],'both'),dd,pp
if __name__=='__main__':
  for P in (('AD',),('CD',),('AD','CD'),('AB','BC')):
      O={}
      for n,z in (('seen',d),('12B+Al',R)): z=z[z.pair.isin(P)]; k,_,_=cl(z,0); O[n]=z.groupby([k,pd.cut(z.vax,RB,right=False)],observed=False).w.sum().unstack().round(1)
      print(P); print(pd.concat(O,axis=1).T.unstack(0).T.to_string() if 0 else pd.concat(O).to_string())
