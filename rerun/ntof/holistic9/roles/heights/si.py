import numpy as np,pandas as pd
P='../../holistic2/protons/'; D=pd.read_csv(P+'per_run.csv').set_index('run'); H=np.load(P+'tofh.npz'); print(len(H.files),H['224470'].shape)
F=[224470,224471,224473,224474]; N=[r for r in D.index if 224456<=r<=224510 and r not in F and str(r) in H.files and D.nomP[r]>100]; print('ref',N)
G=lambda R:(sum(H[str(r)].reshape(4,-1).sum(0) for r in R).astype(float),D.nomP[R].sum())
a,pa=G(F); b,pb=G(N); e=np.arange(3.5,7.301,.02); print(a.size,len(e)); 
c=(e[1:]+e[:-1])/2; t=10**c*1e-9; L=18.9+.15; E=.5*1.674927e-27*(L/t)**2/1.602177e-19
n=a.size
rows=[]
for i in range(0,n-3,4):
    A,B=a[i:i+4].sum(),b[i:i+4].sum()
    if A>200: rows.append(dict(t_us=10**e[i+2]/1e3,E_eV=float(np.interp(i+2,np.arange(n),E)),ratio=A/B*pb/pa,err=(1/A+1/B)**.5*A/B*pb/pa))
R=pd.DataFrame(rows); R.to_csv('lead_filter_silicon.csv',index=False); print(R.round(4).to_string())
for k in ('fsP','fsS','pk_par','pkr_par','pa_par','PI_par','th_par','ev_par','pk_ded','pkr_ded','pa_ded','PI_ded','th_ded','ev_ded','th','ep','ev','kev'): print(k,round(D.loc[F,k].mean()/D.loc[N,k].mean(),4))
for r in F: print(r,D.loc[r,['date','n','nomP','ded','th','ep']].tolist())
