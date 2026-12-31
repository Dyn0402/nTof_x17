import pandas as pd,numpy as np
r=pd.read_parquet('rest2.parquet'); R=pd.read_parquet('mod_all.parquet'); near=(r.doca<20)&(r.vax<60); far=(r.doca>40)|(r.vax>100)
for nm,k in (('near',near),('far',far)): z=r[k&(r.ms>26)]; print(nm,len(z),'runs 84-119 / 120-162',(z.f.str[4:7].str.strip('_').astype(int)<120).sum(),(z.f.str[4:7].str.strip('_').astype(int)>=120).sum(),'ms 26-36-46-61-76',np.histogram(z.ms,[26,36,46,61,76])[0],'plastic1 mV quant',np.percentile(z.pl1,[16,50,84]).round(),'plastic2>30: %.3f'%(z.pl2>30).mean(),'late rms(|l|<5) %.2f'%z.late[z.late.abs()<5].std(),'mean by lab',z.groupby('lab').late.mean().round(2).to_dict())
f=pd.read_parquet('off.parquet'); print('displaced near, good:',len(f[~f.pair.isin(['AC','BD'])]))
