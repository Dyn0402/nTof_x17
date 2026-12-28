import pandas as pd
for f in('gains.csv','gains_c.csv'):
    g=pd.read_csv(f); g.loc[(g.per=='none')&(g.bar=='B1'),'H']=.128 if 'c' in f[5:7] else .128; g.to_csv(f,index=False)
