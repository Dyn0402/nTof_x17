from lib import *
# B, run 161: hit activity of B in every trigger against wall-clock, all times > 12 ms, own triggers loose
T=[]
for f in sorted(glob.glob('meas/run_161*.pkl')):
    R=pd.read_pickle(f); arm=sel(R['F'],10,76,0,0); d=R['B']['y']; on=arm==1; k=os.path.basename(f); 
    T.append(pd.DataFrame(dict(t=pd.Timestamp('20'+k.split('__')[2][:6]+' '+k.split('__')[2][7:12].replace('H',':'))+pd.to_timedelta(R['ts'][on]*1e-8,unit='s'),h=(d.n[on]>=3).to_numpy(),a=d.a[on].fillna(0).to_numpy())))
T=pd.concat(T).set_index('t').sort_index(); q=T.resample('2min').agg(n=('h','size'),eff=('h','mean'),a=('a',lambda x:x.quantile(.6))); print(q[q.n>30].round(2).to_string())
