import pandas as pd,numpy as np,os
s68=lambda x:(np.nanquantile(x,.84)-np.nanquantile(x,.16))/2; S=pd.read_parquet('bend_A.parquet'); O=[]; R=np.random.default_rng(0)
def row(n,d): 
    b=lambda v:np.std([s68(R.choice(v,len(v))) for _ in range(200)]); x,y=d.x_b_s.dropna().to_numpy(),d.y_b_s.dropna().to_numpy(); O.append(dict(s=n,n=len(d),sx=s68(x),ex=b(x),sy=s68(y),ey=b(y),mx=np.median(x),my=np.median(y),big=np.mean(np.r_[abs(x),abs(y)]>1.),c2=np.nanmedian(d.x_b_chi_line/d.x_b_dof)))
row('sim A 4.6-13 MeV',S[S.ke>4.6]); row('sim A 0.8-1.7',S[S.ke.between(.8,1.7)])
for a in 'AC':
    for w in ('b12','cos'):
        f=f'benddata_{a}_{w}.parquet'
        if os.path.exists(f):
            d=pd.read_parquet(f)
            if len(d)>50: d=d[(d.x_q_sum+d.y_q_sum).between(1200,9000)]; row(f'data {a} {w}',d); row(f'data {a} {w} centre |tan|<.2',d[(d.tanx.abs()<.2)&(d.tany.abs()<.2)])
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('benddata.csv',index=False)
