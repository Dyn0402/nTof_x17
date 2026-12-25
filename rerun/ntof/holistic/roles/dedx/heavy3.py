"""Response to heavy ionisation: reconstructed charge against true deposit in the digitised samples; and the high end of the data spectrum against time (rate per own/other trigger, > 10 x, > 20 x)."""
import pandas as pd,numpy as np
for a in 'AC':
    d=pd.read_parquet(f'/media/ucla/work/ntof_pass2/g4lib2/b12_digi/b12_{a}.parquet',columns=['x_ok','y_ok','x_q_sum','y_q_sum','edep_gap','n_tracks','x_n_sat_strips','file']); d=d[(d.x_ok==True)&(d.y_ok==True)&(d.n_tracks==1)]; d['r']=np.log((d.x_q_sum+d.y_q_sum)/d.edep_gap); d['r']-=d.r[d.edep_gap.between(4500,7000)].median(); print(a,d.groupby(pd.cut(d.edep_gap/5500,[.5,1,1.5,2,3,5,8,12,25])).agg(n=('r','size'),r=('r','median'),lo=('r',lambda x:x.quantile(.16)),hi=('r',lambda x:x.quantile(.84)),sat=('x_n_sat_strips','mean')).round(3).to_string())
H=pd.read_parquet('heavy_tracks.parquet') if __import__('os').path.exists('heavy_tracks.parquet') else None
if H is not None:
    H=H[~H.cosmic]; b=[2,4,6,8,10,13,17,25,40,76]; H['bb']=pd.cut(H.ms,b); print(H.groupby(['own','bb'],observed=True).r.agg([('n>5','size'),('n>10',lambda x:(x>np.log(10)).sum()),('n>20',lambda x:(x>np.log(20)).sum()),('n>40',lambda x:(x>np.log(40)).sum()),('n>100',lambda x:(x>np.log(100)).sum())]).to_string())
