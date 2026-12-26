"""hv4.py -- does the track fraction fall where the HV log says so, and is every low acquisition on the list?  -> hv_tagcheck.csv"""
import pandas as pd,numpy as np
from scipy.stats import binom
pd.set_option('display.width',220)
O=pd.read_parquet('cache/hvval.parquet'); O['t']=pd.to_datetime(O.m*60,unit='s')
print('A minute by minute around the trip'); z=O[(O.run=='run_162')&(O.t>='2026-08-10 05:46')&(O.t<='2026-08-10 06:14')].groupby(['t','arm'])[['size','sum']].sum().unstack(); print(pd.DataFrame({a+b:z[(b2,a)] for a in 'AC' for b,b2 in (('_n','size'),('_trk','sum'))}).fillna(0).astype(int).assign(fA=lambda q:(q.A_trk/q.A_n).round(2),fC=lambda q:(q.C_trk/q.C_n).round(2)).to_string())
print('first minutes after a ramp'); 
for r,s in ((81,'stat090_0000'),(162,'stat090_0000'),(162,'stat090_0010')):
    q=O[(O.run==f'run_{r}')&(O.subrun==s)]; m0=q.m.min(); 
    for a in 'ACD': y=q[(q.arm==a)]; e=y[y.m<=m0+2][['size','sum']].sum(); l=y[y.m>m0+10][['size','sum']].sum(); print(r,s,a,'first 3 min %.3f +- %.3f (n %d), later %.3f'%(e['sum']/e['size'],(e['sum']/e['size']*(1-e['sum']/e['size'])/e['size'])**.5,e['size'],l['sum']/l['size']))
# per tag and per minute outliers against a running median of the arm
for lev,nm,mn in (('tag','acquisition',30),('m','minute',12)):
    for a in 'ACD':
        g=O[O.arm==a].groupby((['run','subrun','tag'] if lev=='tag' else ['run','subrun','m']))[['size','sum']].sum().reset_index(); g=g.sort_values(['tag'] if lev=='tag' else ['m']); g=g[g['size']>=mn]; f=g['sum']/g['size']; ref=f.rolling(41,center=True,min_periods=5).median(); p=binom.cdf(g['sum'],g['size'],ref); g['f']=f;g['ref']=ref;g['p']=p; z=(g['sum']-g['size']*ref)/np.sqrt(g['size']*ref*(1-ref)); g['z']=z
        b=g[g.p<1e-5]; print(f'{a}: {len(g)} {nm}s, rms z {z.std():.2f} (robust {1.4826*z.abs().median():.2f}); low with p < 1e-5: {len(b)} (expected {len(g)*1e-5:.2f})'); print(b.head(25).round(4).to_string()) if len(b) else 0
        g.assign(arm=a).to_csv(f'cache/hvcheck_{nm}_{a}.csv',index=False)
