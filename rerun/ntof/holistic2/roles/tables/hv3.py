import pandas as pd,numpy as np
pd.set_option('display.width',250,'display.max_rows',500)
R=pd.read_csv('hv_low_all.csv'); D=pd.read_parquet('cache/hv.parquet')
print('NAN'); print(R[R.kind=='nan'].groupby('t0').first())
print('START ramps'); print(R[(R.from_start<=90)&(R.dur>5)][['arm','ch','kind','run','subrun','prod','t0','t1','dur','vmin','vmax','from_start']].to_string())
x=R[(R.arm!='B')&(R.kind=='low')&(R.dur<=5)]; print('short, not B'); print(x.groupby(['arm','ch','run']).agg(n=('n','size'),s=('dur','sum'),lo=('vmin','min'),hi=('vmax','max')).T.to_string())
print(x[(x.vmin<515)|(x.dur>2)].to_string())
b=R[(R.arm=='B')&(R.ch=='dr')&(R.dur<=5)]; print('B recharge dips',len(b),b.vmin.min())
d=D[(D.t>='2026-08-10 05:52:20')&(D.t<='2026-08-10 06:02:00')]; print(d[['t','A_dr_power','A_dr_vmon','A_dr_imon','A_rs_vmon','A_rs_imon','C_rs_vmon']].iloc[list(range(0,40,2))+list(range(40,len(d),12))].to_string())
