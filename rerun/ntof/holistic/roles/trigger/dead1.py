"""dead1.py FILE: spacing of consecutive DREAM triggers by order n: minimum and low quantiles of t(k)-t(k-n) at 1.5-10 ms, where the read-out is saturated"""
import sys,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic/'; n=sys.argv[1]; E=pd.read_parquet(H+f'match/slimev/{n}_events.parquet').sort_values(['bunch','t_dream_ns']); g=E.groupby('bunch').t_dream_ns
for lo,hi in ((1.2,3),(3,10),(12,25)):
    print(lo,hi)
    for k in range(1,9):
        d=(E.t_dream_ns-g.shift(k))/1e3; m=(E.t_dream_ns>lo*1e6)&(E.t_dream_ns<hi*1e6)&(g.shift(k)>.9e6); d=d[m].dropna(); print(k,len(d),'q0,.1,1,5,25,50,75,95,99:',np.percentile(d,[0,.1,1,5,25,50,75,95,99]).round(1))
# pattern: histogram of spacing k=1 at 1.5-10 ms
d=(E.t_dream_ns-g.shift(1))/1e3; m=(E.t_dream_ns>1.5e6)&(E.t_dream_ns<10e6); h,e=np.histogram(d[m],np.r_[0:400:10]); print(dict(zip(e[:-1].astype(int),h)))
q=E[E.bunch.isin(E.bunch.unique()[5:9])&(E.is_flash==0)]; print([ (b,(x.t_dream_ns.iloc[:22]/1e3).round(0).astype(int).tolist()) for b,x in q.groupby('bunch')])
