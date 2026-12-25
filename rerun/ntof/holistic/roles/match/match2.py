from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
S=pd.read_csv('seg.csv');B=pd.read_parquet('bunch_match.parquet');T=pd.read_csv('tslice.csv')
print(S.describe().T.to_string()); 
B['f']=B.nm/B.n; big=B[B.n>=20]; print(len(B),len(big)); print(big.f.quantile([0,1e-5,1e-4,1e-3,.01,.05,.5]))
print('bunches f<0.8:',(big.f<.8).sum()); print(big[big.f<.75].sort_values('f').head(40)[['run','subrun','ntof_run','bunch','n','f','rmed','rw','t1','t2','intensity_e10','da','dk','nfl']].to_string())
# expected number from a binomial with the segment mean
from scipy.stats import binom
fs=S.set_index(['run','subrun','ntof_run']).f; p=fs.reindex(pd.MultiIndex.from_frame(big[['run','subrun','ntof_run']])).to_numpy(); P=binom.cdf(big.nm,big.n,p); print('binom p<1e-4:',(P<1e-4).sum(),'expected',len(big)*1e-4,' p<1e-7',(P<1e-7).sum())
print(B[(B.n<20)&(B.has_beam==1)][['run','subrun','bunch','n','f','intensity_e10','t1']].to_string())
print('first trigger time quantiles',B.t1.quantile([0,1e-4,.5,.999])); print('t1<0.99',(B.t1<.99).sum(),'nfl!=1',(B.nfl!=1).sum())
B['par']=B.intensity_e10<600; print(B.groupby('par').agg(n=('n','sum'),nm=('nm','sum'),b=('n','size')).assign(f=lambda d:d.nm/d.n,per=lambda d:d.n/d.b))
G=T.groupby('t').agg(n=('n','sum'),nm=('nm','sum'),w=('w','median'),wmax=('w','max'),off=('off','median'),offlo=('off','min'),offhi=('off','max'));G['f']=G.nm/G.n;print(G)
print('largest |residual median| per bunch, n>=20:'); print(big.rmed.abs().quantile([.5,.99,.9999,1])); print(big.rw.quantile([.5,.99,.9999,1])); 
big=big.copy(); big['da_a']=big.da.abs(); print(big.sort_values('da_a').tail(6)[['run','subrun','bunch','n','f','da','dk','rmed']]); print(big.dk.abs().quantile([.5,.99,.9999,1]))
