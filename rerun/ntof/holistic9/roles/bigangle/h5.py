import pandas as pd,numpy as np,os,sys
n=pd.read_parquet('nowall.parquet'); n=n[~n.pair.isin(['AC','BD'])&n.good&(n.arm2!='B')&(n.arm1!='B')].drop_duplicates(['f','pid']); e=np.sqrt(n.t_arr_err_ns2.astype(float).fillna(60)**2+400); n=n[((n.t_arr_ns2.astype(float)/e).abs()<2.5)&(n.vax<150)]
i=pd.read_parquet('in.parquet'); i=i[~i.pair.isin(['AC','BD'])&i.good&i.tok&(i.arm2!='B')&(i.arm1!='B')&i.near&(i.vax<150)].drop_duplicates(['f','pid'])
for nm,z in (('wall',i),('no wall',n)):
    print(nm,len(z),'corr x',round(np.corrcoef(z.x_local1,z.x_local2)[0,1],2),'corr y',round(np.corrcoef(z.y_local1,z.y_local2)[0,1],2),'dy hist 10 mm',np.histogram(z.y_local2-z.y_local1,np.arange(-60,61,10))[0],'dy rms %.0f'%(z.y_local2-z.y_local1).std()); 
    for p in ('AD','CD'):
        q=z[z.pair==p]; print('  ',p,'|dx| small',np.histogram(q.x_local2-q.x_local1,np.arange(-300,301,50))[0],'sum',np.histogram(q.x_local2+q.x_local1,np.arange(-300,301,50))[0],'strip lengths',q.drift_len_mm2.median().round(1),'open',np.percentile(q.open,[16,50,84]).round())
    a=z[z.arm2=='A']; print('   q_total2',z.groupby('arm2').q_total2.median().round().to_dict())
o=pd.read_parquet('../../holistic4/pairs2/cache/pairs_off.parquet'); print(len(o))
