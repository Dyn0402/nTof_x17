import numpy as np,pandas as pd,matplotlib.pyplot as plt
E=pd.read_parquet('cache/b_time.parquet'); E=E.drop_duplicates(['tag','ev'])
T=pd.read_parquet('cache/trk_B.parquet',columns=['tag','ev','gated','x_local','x_q_u90','y_q_u90','q_total','chi2dof_x','wall_B'],filters=[('ms','>=',20),('gated','==',True)])
E['has']=pd.MultiIndex.from_frame(E[['tag','ev']]).isin(pd.MultiIndex.from_frame(T[['tag','ev']])); E['m']=E.since/60
d=E[E.coinc_B.fillna(False).astype(bool)]; e=np.r_[0,.25,.5,1,1.5,2,3,4,5,6,8,10,12,15,20,25,30,40,60,90]; k=np.digitize(d.m,e)-1; r=[]
M=T.merge(E[['tag','ev','m']],on=['tag','ev']); q=np.digitize(M.m,e)-1
for j in range(len(e)-1):
    a=d[k==j]; t=M[q==j]; 
    if len(a)<100: continue
    p=a.has.mean(); r.append(dict(t0=e[j],t1=e[j+1],trig=len(a),eff=p,err=(p*(1-p)/len(a))**.5,u90=t.x_q_u90.median(),u90y=t.y_q_u90.median(),q=t.q_total.median(),chi2=t.chi2dof_x.median(),wall=t.wall_B.mean()))
R=pd.DataFrame(r); R.to_csv('b_spark_stack.csv',index=False); print(R.round(3).to_string()); print('share of B triggers with < 8 min since a spark',(d.m<8).mean(),' eff there',d[d.m<8].has.mean(),' overall',d.has.mean())
f,ax=plt.subplots(1,2,figsize=(10,3.6)); x=(R.t0+R.t1)/2; ax[0].errorbar(x,R.eff,R.err,fmt='o',ms=3); ax[0].set_ylabel('B: track fraction of B triggers (>= 20 ms)'); ax[1].plot(x,R.u90,'o-',label='x view'); ax[1].plot(x,R.u90y,'s-',label='y view'); ax[1].set_ylabel('median 90 % drift time [ns]'); ax[1].legend()
for a in ax: a.set_xlabel('minutes since the last recharge of the B cathode'); a.grid(alpha=.3)
f.tight_layout(); f.savefig('fig_B_since_spark.png',dpi=110)
