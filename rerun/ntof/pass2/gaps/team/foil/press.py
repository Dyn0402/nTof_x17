"""press.py -- does the SHAPE of the T map move with station pressure (Cointrin), its 6 h change, gas flow or water vapour? Shape = ln T(long third of the chamber) - ln T(short third), by the chamber's own map; chunks of equal statistics in time order."""
from fl import *; import map2,glob,pandas as pd
g=pd.read_csv(H/'env/gve_t_recent.csv',sep=';'); g['t']=pd.to_datetime(g.reference_timestamp,format='%d.%m.%Y %H:%M')+pd.Timedelta('2h'); g=g.set_index('t')[['prestas0','pva200s0','tre200s0']].apply(pd.to_numeric,errors='coerce')
f=pd.concat([pd.read_csv(x,usecols=['timestamp','total_flow_lnh'],parse_dates=['timestamp']) for x in sorted(glob.glob(str(H/'env/gas_flow_*.csv')))]).set_index('timestamp').apply(pd.to_numeric,errors='coerce').resample('10min').median()
e=g.join(f,how='inner').loc['2026-07-27':'2026-08-10']; e['dp6']=e.prestas0-e.prestas0.shift(36); print(e.loc['2026-07-27':].describe().loc[['min','25%','50%','75%','max']].round(2).to_string())
z=np.load(H/'map2.npz'); rng=np.random.default_rng(3); F=np.arange(-200,201,25.)
for arm,nc in (('D',14),('C',20),('A',20)):
    d=map2.ev(arm); G=fitter(arm); T=z[f'{arm}_T'].copy(); T[(abs(z[f'{arm}_Tx']-z[f'{arm}_Ty'])>120)|(T<450)|(T>1450)]=np.nan
    T[:, :1]=np.nan;T[:,-1:]=np.nan;T[:1]=np.nan;T[-1:]=np.nan
    m=T[(np.digitize(d['v'],F)-1).clip(0,15),(np.digitize(d['u'],F)-1).clip(0,15)]; q=np.nanquantile(m,[1/3,2/3]); o=np.argsort(d['tm']); R_=[]
    for c in np.array_split(o,nc):
        t=lambda i:np.mean([G.fit(np.median(d[p][i],0))[1] for p in 'XY']); hi,lo=c[m[c]>q[1]],c[m[c]<q[0]]; s=lambda i:rng.choice(i,min(len(i),2500))
        v=np.log(t(hi)/t(lo)); er=np.std([np.log(t(s(hi))/t(s(lo))) for _ in range(10)])*np.sqrt(min(len(hi),2500)/len(hi)); tt=pd.to_datetime(np.median(d['tm'][c]),unit='s')
        k=e.index.get_indexer(pd.to_datetime(d['tm'][c[::20]],unit='s'),method='nearest'); w=e.iloc[k].mean(); R_.append((v,er,w.prestas0,w.dp6,w.total_flow_lnh,w.pva200s0,t(c)))
    r=np.array(R_,float); y,s=r[:,0],np.maximum(r[:,1],.003); mu=np.sum(y/s**2)/np.sum(1/s**2); print(arm,'contrast mean %.3f'%mu,'chi2 const %.1f/%d'%(np.sum(((y-mu)/s)**2),nc-1),'err med %.3f'%np.median(s))
    for i,l,u in ((2,'pressure /hPa',1),(3,'dp6 /hPa',1),(4,'flow /(l/h)',1),(5,'water vapour /hPa',1)):
        x=r[:,i]; k=np.isfinite(x)
        if np.ptp(x[k])<1e-3: print('   ',l,'constant, range',np.ptp(x[k])); continue
        c,cov=np.polyfit(x[k],y[k],1,w=1/s[k],cov='unscaled'); print('    %-18s slope %+.4f +- %.4f  range %.2f..%.2f  -> effect over range %+.3f +- %.3f'%(l,c[0],cov[0,0]**.5,x[k].min(),x[k].max(),c[0]*np.ptp(x[k]),cov[0,0]**.5*np.ptp(x[k])))
