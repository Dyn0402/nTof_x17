import pandas as pd,numpy as np,glob,os,sys
n=pd.read_parquet('nowall.parquet'); n=n[~n.pair.isin(['AC','BD'])&n.good&(n.arm2!='B')].drop_duplicates(['f','pid']); e=np.sqrt(n.t_arr_err_ns2.astype(float).fillna(60)**2+400); z0=n.t_arr_ns2.astype(float)/e; n['it']=z0.abs()<2.5
i=pd.read_parquet('in.parquet'); i=i[~i.pair.isin(['AC','BD'])&i.good&i.tok&(i.arm2!='B')&i.near].drop_duplicates(['f','pid'])
W=[0,20,60,100,150]; print('pull of tracks without wall',np.histogram(z0,[-20,-10,-5,-2.5,0,2.5,5,10,20])[0])
for a in 'ACD': print(a,'with wall',np.histogram(i.vax[i.arm2==a],W)[0],'| no wall in 1 us, in time',np.histogram(n.vax[(n.arm2==a)&n.it],W)[0],'| not in time',np.histogram(n.vax[(n.arm2==a)&~n.it],W)[0])
os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.path.insert(0,'.'); import simlib as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; d,N=S.read([X+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')])
x=d[d.tr&d.trk]; j=x.merge(d[d.trk|d.wall],on='id',suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~(j.arm1+j.arm2).isin([1,5])]; L=np.array(list('DBAC')); j['w']=np.where(j.tr2,.5,1.)
print('sim 2.1e6 decays: neighbour with track / of these wall'); print(j[j.trk2].groupby(L[j.arm2[j.trk2]]).agg(n=('w','sum'),wall=('wall2','mean'),ke=('ke2','median'))); q=j[j.trk2]; print(q.groupby(pd.cut(q.ke2,[0,.4,.7,1,1.5,2.5,15]),observed=False).wall2.agg(['size','mean']).round(2).T.to_string()); print('triggers',len(x),'walls',j.wall2.sum())
