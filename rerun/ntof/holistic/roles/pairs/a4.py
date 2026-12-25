from lib import *
B=pd.read_parquet('cache/pairs_beam.parquet'); nB=pd.read_parquet('cache/counts_beam.parquet'); s=pd.read_parquet('cache/singles_beam.parquet')
bt=[-600,-400,-300,-200,-150,-100,-60,-30,0,30,60,100,150,200,300,400,600]; pd.set_option('display.width',220)
for a in 'AC':
    t={}
    for lo,hi in ((5,6),(6,8),(8,10),(10,12),(12,16),(16,25),(25,40),(40,76)):
        b=B[(B.arm==a)&(B.ms>=lo)&(B.ms<hi)&(B.sep>24)]; N=((nB.arm==a)&(nB.ms>=lo)&(nB.ms<hi)).sum(); t[f'{lo}-{hi}']=np.histogram(b.t02-b.t01,bt)[0]/N*1e5
    t=pd.DataFrame(t); t.insert(0,'dt0',[f'{x}..{y}' for x,y in zip(bt,bt[1:])]); print(a); print(t.round(0).to_string(index=False))
    h=[-800,-400,-300,-200,-150,-100,-50,0,50,100,150,200,300]; q=s[s.arm==a]
    print(pd.DataFrame({f'{lo}-{hi} conf{int(cf)}':np.histogram(((q.x_t0+q.y_t0)/2)[(q.ms>=lo)&(q.ms<hi)&((q['wall_'+a]&q['plastic_'+a])==cf)],h,)[0] for lo,hi in ((5,8),(12,16),(25,76)) for cf in (True,False)},index=h[:-1]).pipe(lambda x:(x/x.sum()*100).round(1)).to_string())
