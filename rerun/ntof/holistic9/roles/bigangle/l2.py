import pandas as pd,numpy as np; pd.set_option('display.width',220)
o=pd.read_parquet('sing.parquet'); o['off']=(o.st-o.sm)*np.sign(o.st)*o.arm.map(dict(A=245.3,C=233.9,D=251.3)); B=[-.9,-.7,-.6,-.5,-.4,-.3,-.15,0,.15,.3,.4,.5,.6,.7,.9]
for a in 'ACD':
    z=o[(o.arm==a)]; g=z.good; r=z.groupby(pd.cut(z.st,B),observed=False); t=pd.DataFrame(dict(n=r.size(),good=r.good.mean(),off45=(g&(z.off>45)).groupby(pd.cut(z.st,B),observed=False).mean(),off100=(g&(z.off>100)).groupby(pd.cut(z.st,B),observed=False).mean(),neg45=(g&(z.off<-45)).groupby(pd.cut(z.st,B),observed=False).mean(),med_sm=r.sm.median())); print(a); print(t.round(4).to_string())
