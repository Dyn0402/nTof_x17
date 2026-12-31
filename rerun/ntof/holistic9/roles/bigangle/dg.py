import pandas as pd,numpy as np
r=pd.read_parquet('rest2.parquet').drop(columns=['g1','g2'],errors='ignore'); d=pd.read_parquet('in.parquet')[['f','pid','mv2','g2']].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); r=r.merge(d[['f','pid','g2']],on=['f','pid']); near=(r.doca<20)&(r.vax<60); r['dl']=r.late-r.lab.map(r[near].groupby('lab').late.median())
for l in ('A>D','C>D','D>A','D>C','B>A','B>C'):
    z=r[(r.lab==l)&~((r.doca<20)&(r.vax<60))]; print(l,'wall group prompt (<.8)',np.bincount(z.g2[z.dl<.8].astype(int),minlength=4),'late (>1.5)',np.bincount(z.g2[z.dl>1.5].astype(int),minlength=4),'late: track place at the fired group?')
z=r[(r.lab=='C>D')&(r.dl>1.5)&(r.g2==3)]; print('C>D late group 3: place z',np.histogram(z.p0_z2,np.arange(-220,221,40))[0],'slope toward C',np.histogram(-z.mx,np.arange(-.5,.51,.1))[0],'q',z.q_rel2.astype(float).median(),'mv2',z.mv2.median(),'height diff y2-y1 rms',(z.p0_y2-z.p0_y1).std(),'arr pull',np.histogram(z.pull.astype(float),np.arange(-2.5,2.6,1))[0],'chi',z.chi2dof_x2.median(),'runs',z.f.str[:7].nunique(),z.f.str[:7].value_counts().head(4).to_dict(),'late',np.histogram(z.dl,np.arange(1.5,8,1))[0])
print(z.groupby(pd.cut(z.p0_z2,[-250,-150,-100,0,250]),observed=False)[['p0_x1','d_x1','phi','vax','doca']].median().round(2).to_string())
for l in ('A>D','D>C','D>A','B>A'):
    z=r[(r.lab==l)&(r.dl>1.5)]; c='p0_z2' if l[2] in 'DB' else 'p0_x2'; print(l,'late, place by wall group'); print(pd.crosstab(z.g2,pd.cut(z[c],np.arange(-240,241,80))).to_string())
