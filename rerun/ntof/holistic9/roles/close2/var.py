"""var.py -- 8-10 ms by the time method: windows, classes, halves, distance"""
import pandas as pd,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; Ul={'A':.065,'C':.047}; d=pd.read_parquet(H+'early_tracks.parquet',columns=['arm','own','ms','intensity_e10','tag','event_id','nrun']); d=d[d.own&(d.ms>=8)].drop_duplicates(['arm','tag','event_id']); P={a:pd.read_parquet(H+f'pairs_early_{a}.parquet') for a in 'AC'}; S={'all':lambda x:x.ms>0,'dedicated':lambda x:x.intensity_e10>600,'parasitic':lambda x:x.intensity_e10<=600,'even':lambda x:x.nrun%2==0,'odd':lambda x:x.nrun%2==1}
def est(a,sel,cw,sw,x=None):
    p=P[a]; p=p if x is None else p[p['sep'].between(*x)]; g=d[d.arm==a]; D=abs(p['dt']); k=2*cw/(sw[1]-sw[0]); g_=.94*k*(1 if sw[1]<=480 else 1.); L,LN=p.ms.between(40,76),g.ms.between(40,76).sum(); c0,s0=(L&(D<cw)).sum()/LN,(L&D.between(*sw)).sum()/LN; tot=L.sum()/LN-Ul[a]/100*(1 if x is None else np.nan); e=p.ms.between(8,10)&S[sel](p); N=(g.ms.between(8,10)&S[sel](g)).sum(); c,s=(e&(D<cw)).sum(),(e&D.between(*sw)).sum(); r=(c0-g_*s0)/tot; return 100*(c-g_*s)/N/r,100*np.sqrt(c+g_*g_*s)/N/r
for sel in S: print(sel,{a:'%.2f +- %.2f'%est(a,sel,120,(240,480)) for a in 'AC'})
for cw,sw in ((120,(200,480)),(90,(240,480)),(150,(240,480)),(120,(240,400)),(120,(300,480))): 
    k=1.
    print(cw,sw,{a:'%.2f +- %.2f'%est(a,'all',cw,sw) for a in 'AC'})
