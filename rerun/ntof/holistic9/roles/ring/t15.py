from t1 import *; import glob
m=pd.read_parquet('mod_r2.parquet'); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; bs=sorted(f[:-6] for f in glob.glob(N6+'/sim/r2_*_n.txt'))
A=pd.concat([pd.read_parquet(b+'_arms.parquet',columns=['event','arm','t_wall']).assign(rid=lambda a,i=i:i*10**8+a.event) for i,b in enumerate(bs)])
ID=dict(D=0,B=1,A=2,C=3); m=m[m.kind=='b12'].copy(); m['a1']=m.t.map(ID).astype(int)
m=m.merge(A.rename(columns=dict(arm='a1',t_wall='t1'))[['rid','a1','t1']],on=['rid','a1']).merge(A.rename(columns=dict(arm='a2',t_wall='t2'))[['rid','a2','t2']],on=['rid','a2']); m['dt']=m.t2-m.t1; m.to_parquet('mod_t.parquet'); q=m[(m.c1.abs()<20)&(m.a2!=1)]; print(len(m),q.dt.describe().round(2).to_dict())
b0=np.average(q.dt[q.c2.abs()<20],weights=q.w[q.c2.abs()<20])
for a,b in ((0,20),(20,45),(45,100),(100,300)): k=q.c2.abs().between(a,b); y=q[k]; mu=np.average(y.dt,weights=y.w); print('Geant4 c2',a,b,'mean %.2f (to first bin %.2f), >1.5 ns later %.3f, ke2 mean %.2f'%(mu,mu-b0,y.w[y.dt-b0>1.5].sum()/y.w.sum(),np.average(y.ke2,weights=y.w)))
for a,b in ((0,.7),(.7,1),(1,1.5),(1.5,3),(3,20)): y=q[q.ke2.between(a,b)]; print('ke',a,b,'dt %.2f'%np.average(y.dt,weights=y.w),'share c2>45: %.2f'%(y.w[y.c2.abs()>45].sum()/y.w.sum()))
