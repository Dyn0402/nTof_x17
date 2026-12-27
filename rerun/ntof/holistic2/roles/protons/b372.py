import pandas as pd,numpy as np
a=pd.read_csv('beam_intensity_2026-07-10.csv'); b=pd.read_csv('bct372_beam_intensity_2026-07-10.csv')
a=a.sort_values('unix_ts'); b=b.sort_values('unix_ts'); print(a.unix_ts.min(),a.unix_ts.max(),b.unix_ts.min(),b.unix_ts.max(),len(a),len(b))
u=a.unix_ts.to_numpy();v=a.intensity_e10.to_numpy();t=b.unix_ts.to_numpy();w=b.intensity_e10.to_numpy()
for s in np.arange(-1.2,1.21,.1):
    i=np.clip(np.searchsorted(u,t+s),1,len(u)-1); i=np.where(abs(u[i]-t-s)<abs(u[i-1]-t-s),i,i-1); m=(abs(u[i]-t-s)<.05)&(w>100)&(v[i]>100)
    if m.sum()>50: r=v[i][m]/w[m]; print(round(s,1),m.sum(),np.percentile(r,[5,16,50,84,95]).round(4),[ (np.median(r[(w[m]>x)&(w[m]<y)]).round(4),((w[m]>x)&(w[m]<y)).sum()) for x,y in((200,500),(600,1000))])
print(b[b.intensity_e10>100].head(12)); print(a[a.intensity_e10>100].head(12))
