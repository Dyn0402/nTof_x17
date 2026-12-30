"""dat.py -- data side, own geometry: neighbour pairs, rings, in time / displaced / arrival failed, pairs against events, beam-off neighbours."""
import numpy as np,pandas as pd
P='/media/ucla/work/ntof_pass2/holistic4/pairs2/cache/'; CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); RG=[0,20,60,100,150]
def geom(d):
    p,u,q,v=[d[[f'{c}_{x}{i}' for x in 'xyz']].to_numpy(float) for i in '12' for c in ('p0','d')]; n=np.cross(u,v); n/=np.linalg.norm(n,axis=1)[:,None]; doca=np.abs(((q-p)*n).sum(1))
    m=np.stack([u,-v,n],2); s=np.linalg.solve(m,(q-p)[...,None])[...,0]; V=(p+s[:,:1]*u+q+s[:,1:2]*v)/2; w=V-CAP; return doca,np.linalg.norm(np.cross(w,AX),axis=1),w[:,1]+CAP[1]*0,V,np.degrees(np.arccos((u*v).sum(1).clip(-1,1)))
def load(f):
    d=pd.read_parquet(P+f); d=d[~d.pair.isin(['AC','BD'])].reset_index(drop=True); a,b,c,V,o=geom(d); d['doca2'],d['vax2'],d['vy2'],d['open2']=a,b,c,o; d[['Vx','Vy','Vz']]=V; d['ring']=pd.cut(d.vax2,RG,right=False,labels=['0-20','20-60','60-100','100-150']); d['base']=(d.doca2<20)&(d.vy2.abs()<45)&d.ring.notna(); return d
def sel(d):
    Z=dict(AB=22.,AD=10.,BC=-8.5,CD=-6.); z=d.pair.map(Z).astype(float); d['late']=(d.y2-d.y1)+np.where(d.arm1<d.arm2,z,-z); e=np.sqrt(d.t_arr_err_ns2.fillna(60)**2+400); d['pull']=(d.t_arr_ns2-d.late)/e; d['tok']=(d.pull.abs()<2.5)|(d.arm2=='B')
    d['s']=np.select([(d.ms>=8)&(d.ms<12),(d.ms>=12)&(d.ms<26),(d.ms>=26)&(d.ms<76)],[0,1,2],-1); d['use']=(d.s>=0)&~(d.pair.str.contains('D')&(d.s<2)); d['inn']=d.late.abs()<8; d['off']=d.late.abs().between(150,600)&(d.late>0); return d
if __name__=='__main__':
    pd.set_option('display.width',220); d=sel(load('pairs_beam.parquet')); d=d[d.base&d.use]; i=d[d.inn].drop_duplicates(['run','sub','pid']); k=['run','sub','event_id']
    g=i[i.tok]; print('passed, pairs'); print(pd.crosstab(g.pair,g.ring,margins=True)); print('events'); u=g.drop_duplicates(k+['ring']); print(pd.crosstab(u.pair,u.ring,margins=True)); print('events with >1 passing pair',(g.groupby(k).size()>1).sum())
    f=i[~i.tok]; print('arrival failed'); print(pd.crosstab(f.pair,f.ring,margins=True)); f2=f.groupby('ring',observed=False).size()/i.groupby('ring',observed=False).size(); print(f2)
    o=d[d.off].drop_duplicates(['run','sub','pid','y2']); print('displaced 150-600, tok / not tok (x 16/450)'); print(pd.crosstab([o.pair,o.tok],o.ring,margins=True))
    n=load('pairs_off.parquet'); n=n[n.base]; print('beam off, all'); print(pd.crosstab(n.pair,n.ring,margins=True)); n['dt']=(n.t_arr_ns1-n.t_arr_ns2).abs(); print('runs',n.run.nunique()); print(n.groupby('ring',observed=False)[['dt','open2','q_rel1','q_rel2']].median()); n['trg']=n[['trig_A','trig_B','trig_C','trig_D']].fillna(False).astype(int).astype(str).agg(''.join,axis=1); print(pd.crosstab([n.pair,n.trg],n.ring)); g.to_parquet('g.parquet'); n.to_parquet('off.parquet'); f.to_parquet('fail.parquet')
