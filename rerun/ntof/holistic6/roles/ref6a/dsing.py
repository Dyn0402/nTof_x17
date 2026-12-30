import pandas as pd,numpy as np
d=pd.read_parquet('ang.parquet'); g=d[d.g]; 
for a in 'ACD': q=g[g.arm==a]; print(a,len(q),np.histogram(q.x_local,[-250,-200,-190,-180,-170,-150,-130,-100,-50,0,50,100,150,170,250])[0]); u=d[(d.arm==a)]; print('  ungated',np.histogram(u.x_local,[-250,-200,-190,-180,-170,-150,-130,-100,-50,0,50,100,150,170,250])[0])
q=g[(g.arm=='D')&(g.x_local<-170)]; print(q.tanx.describe(),q.q_rel.describe(),q.y_local.describe()); print(q.run.value_counts().head(12)); print(np.histogram(q.x_local,30))
