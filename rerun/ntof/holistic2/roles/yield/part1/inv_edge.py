"""inv_edge.py -- plastic edge in MeV that each bar needs to give its measured 12B rate, for a given number of 12B per pulse, against the independently measured edges. Also the ceiling of the acceptance (edge -> 0). -> inv_edge.csv"""
from cells import *
D=pd.read_parquet('cache40.parquet'); d=data(D); c=data(pd.read_parquet('cos.parquet'))*fo; Y=((d-c)/Q/TF).sum(2); eg=np.arange(.2,6.01,.1); G=np.array([sim(np.full((4,2),e),EW)[0].sum(2) for e in eg])*1e3   # [edge,arm,bar]
print('acceptance per 1000 decays, all arms, at edges',{round(float(e),1):round(float(g.sum()),1) for e,g in zip(eg,G) if round(float(e)*10)%5==0})
rows=[]
for N in(630,700,800,900,1000,1100,1200,1300,1400):
    r=dict(N=N)
    for a in range(4):
        for b in(0,1):
            need=Y[a,b]/N*1e3; g=G[:,a,b]; r[f'{ARM[a]}{b+1}']=np.interp(-need,-g,eg) if need<g[0] else np.nan
    rows.append(r)
R=pd.DataFrame(rows).set_index('N'); R.to_csv('inv_edge.csv'); print(R.round(2).to_string())
P_=ED_['plastic']; print(P_[['edge_MeV','edge_MeV_err','MeV_12B_linear','MeV_muon']].T.round(2).to_string())
for col,e in(('edge_MeV',.06),('MeV_muon',.06),('MeV_12B_linear',.06)):
    for N,r in R.iterrows():
        x=np.log(r/P_[col].reindex(r.index)).dropna(); print(col,N,'mean ln(need/meas) %.3f  rms %.3f  chi2(6 %% each, no offset) %.1f / %d'%(x.mean(),x.std(),(x**2).sum()/e**2,len(x)))
