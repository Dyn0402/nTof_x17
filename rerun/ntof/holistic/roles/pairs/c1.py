from lib import *; pd.set_option('display.width',250)
J=pd.read_parquet('cache/cross_beam.parquet'); K=pd.read_parquet('cache/cross_cosmic.parquet'); T=pd.read_parquet('cache/ev_beam.parquet'); TC=pd.read_parquet('cache/ev_cosmic.parquet')
runs=sorted(J.run.astype(str).unique(),key=lambda r:int(r[4:])); h1=runs[::2]; print('half 1 runs',h1); J=J[J.run.astype(str).isin(h1)]
W=[(5,8),(8,12),(12,16),(16,25),(25,40),(40,76)]
for p in ('AC','AD','CD'):
    j=J[J.pair==p]; k=K[K.pair==p]; print('=====',p,'cosmic pairs',len(k))
    for v,e in (('dt',[-900,-200,-150,-100,-60,-30,0,30,60,100,150,200,900]),('open',[0,20,40,60,80,90,100,110,120,130,140,150,160,170,175,180]),('doca',[0,5,10,20,40,80,160,1000]),('vax',[0,10,20,40,80,160,2000])):
        t=pd.DataFrame({f'{lo}-{hi}':np.histogram(j[v][(j.ms>=lo)&(j.ms<hi)],e)[0] for lo,hi in W}|{'cosmic':np.histogram(k[v],e)[0]}); t=(t/t.sum()*100).round(1); t.insert(0,v,e[:-1]); print(t.T.to_string(header=False))
    n={(lo,hi):((T.arm==p[0])&(T.ms>=lo)&(T.ms<hi)).sum() for lo,hi in W}; print('pairs % of tracked',p[0],{w:round(200*len(j[(j.ms>=w[0])&(j.ms<w[1])].ev.unique())/n[w],2) for w in W})
