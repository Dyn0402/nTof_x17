from like import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
arm='A'; O=[]
for f in sorted(glob.glob('outg/*_A.parquet')):
    k=os.path.basename(f)[:-10]; k=k[:-1] if k.endswith('_') else k; t=pd.read_parquet(f'times_{os.path.basename(f)[:-len("_A.parquet")]}.parquet').drop_duplicates('event_id'); O.append(pd.read_parquet(f).merge(t[['event_id','t_ms']],on='event_id').assign(f=k))
b=prep(pd.concat(O),arm).reset_index(drop=True); tr=TR['mx17_A']; gx=lambda a:tr.local_to_global(np.array([a]),np.array([0.]),np.array([0.]))[0][0]; c=prep(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage2/run_79/stat090_0000/A/*_A.parquet'))]),arm); print('x_local 0,100 ->',gx(0.),gx(100.)); Q=dict(x=(664,None),y=(630,None))
def run(d,vw,lab):
    s=sel(c,vw)[vw+'_q_sum']; hi=s.quantile(.98); d=d[(d[vw+'_q_sum']>Q[vw][0])&(d[vw+'_q_sum']<hi)]; v,t=dat(d,vw)
    if len(v)<25: return
    q=summ(scan(v,t)); g=(lambda a:a) if vw=='y' else gx; print(f'{lab:34s} {vw} n={len(v):4d} median {g(q[3]):6.1f} 68% {sorted((round(g(q[2]),1),round(g(q[4]),1)))} best {g(q[0]):.0f}')
for vw in 'yx':
    for k,d in b.groupby('f'): run(d,vw,k)
    for lo,hi in((4,9),(9,14),(14,30)): run(b[(b.t_ms>=lo)&(b.t_ms<hi)],vw,f'{lo}-{hi} ms')
    run(b[b.x_quality_ok.astype(bool)&b.y_quality_ok.astype(bool)&(b.x_q_sum/b.y_q_sum).between(.4,2.5)],vw,'x and y charges match')
    run(c,vw,'3He all') if 0 else None
m=b[b.x_quality_ok.astype(bool)&b.y_quality_ok.astype(bool)&(b.x_q_sum/b.y_q_sum).between(.4,2.5)&(b.x_q_sum>664)]; fig,ax=plt.subplots(2,2,figsize=(10,8))
for j,(d,n) in enumerate(((b,'B4C'),(c.head(6000),'3He'))):
    for i,vw in enumerate('yx'):
        s=sel(d,vw); s=s[s[vw+'_q_sum']>650]; v=s[f'{vw}_local']; t=s[f'tan{vw}']; ax[i,j].plot(v,t,'.',ms=3); ax[i,j].set(title=f'{n} A {vw}',ylim=(-1.1,1.1))
        for src,co in(((-45,'C1'),(-100,'C3')) if vw=='y' else ((0,'k'),)): ax[i,j].plot([-190,190],[(u-src)*.92/L for u in(-190,190)],c=co,lw=.7)
plt.tight_layout(); plt.savefig('look3.png',dpi=75)
