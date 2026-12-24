import pandas as pd,numpy as np,glob
P=pd.read_parquet('/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/g4_pairs.parquet'); e=P[(P.cls=='e+e- (one gamma)')&P.trig]; g=e.gammaE
print('triggered e+e- pairs',len(e),'share 7.6-7.8 MeV %.2f'%g.between(7.6,7.8).mean(),'above 7.8 %.3f'%(g>7.8).mean()); print(g.round(1).value_counts().head(6).to_dict(),'cap',e.cap.value_counts().to_dict())
