"""quant.py -- model-free comparison of the bars: geometry gives every bar the same 12B electrons (geo_only.py, +-3 %), so the height at which the integral rate falls to a given value must scale between bars with the gain only.
Prints that height (mV) per rate level and the ratio to bar A2; a pure gain difference gives a constant row. -> quant.csv"""
from cells import *
D=pd.read_parquet('cache40.parquet'); C=pd.read_parquet('cos.parquet'); KP=dict(A1=38.55,A2=42.87,C1=71.22,C2=68.25,D1=45.64,D2=58.01)
def integ(q,ai,b,V):
    q=q[q.arm==ai]; p=q[['p1','p2']].to_numpy(); g=q[['s0','s1','s2','s3']].to_numpy(); k=((g/TW[ai])>=1).any(1)&(p[:,b]/TP[ai,b]>=p[:,1-b]/TP[ai,1-b]); x=np.sort(p[k,b]); return len(x)-np.searchsorted(x,V)
lev=np.array([12.,11,10,9,8,7,6,5,4,3,2,1.5,1,.7,.5,.3]); out={}; V=np.arange(100,900,1.)
a_=S.A.to_numpy(); sm={}
for ai,a in enumerate(ARM):
    for b in(0,1):
        r=(integ(D,ai,b,V)-integ(C,ai,b,V)*fo)/Q/TF; m=np.maximum.accumulate(r[::-1])[::-1]; out[f'{a}{b+1}']=np.interp(-lev,-m,V,left=np.nan,right=np.nan)
        k=(a_==ai)&((GS/EW[ai])>=1).any(1)&(PS[:,b]>PS[:,1-b]); x=np.sort((PS+zp*.12*np.sqrt(PS*3.4))[k,b]); eg=np.arange(.3,12,.02); n=(len(x)-np.searchsorted(x,eg))/NS; sm[f'{a}{b+1}']=(eg,n)
O=pd.DataFrame(out,index=lev); O[O<=TP.min()]=np.nan
for i,a in enumerate(ARM):
    for b in(0,1): O.loc[O[f'{a}{b+1}']<1.05*TP[i,b],f'{a}{b+1}']=np.nan
O.to_csv('quant.csv'); print('height [mV] at integral rate'); print(O.round(0).to_string()); print('ratio to A2'); print(O.div(O.A2,axis=0).round(2).to_string())
print('muon ratios to A2',{k:round(v/42.87,2) for k,v in KP.items()})
for N in(630,900,1050,1200,1400): print('N',N,'implied mV/MeV at each rate level'); print(pd.DataFrame({c:O[c]/np.interp(-lev/N,-sm[c][1],sm[c][0]) for c in O}).round(1).T.to_string())
