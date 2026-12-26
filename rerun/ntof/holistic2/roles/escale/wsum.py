"""wall group sums of singles: pair the two ends within 50 ns (time offsets per group removed) -> histograms; rate per pulse; compare B4C (224450) and 3He (224457)"""
from ll import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def sums(d,t0=2.,t1=12.):
    o={}
    d=d[(d.t>t0)&(d.t<t1)&(d.fam==0)]
    for a in range(4):
        for g in range(4):
            e=[d[(d.arm==a)&(d.ch==2*g+i)].sort_values(['bunch','tof']) for i in(1,2)]; k=[x.bunch.to_numpy('f8')*1e9+x.tof.to_numpy() for x in e]; A=[x.amp.to_numpy() for x in e]
            def near(sh): j=np.clip(np.searchsorted(k[1],k[0]+sh),1,len(k[1])-1); return np.where(np.abs(k[1][j]-k[0]-sh)<np.abs(k[1][j-1]-k[0]-sh),j,j-1)
            j=near(0); dt=k[1][j]-k[0]; h,b=np.histogram(dt,np.arange(-40,41,1)); t=b[h.argmax()]+.5; j=near(t); ok=np.abs(k[1][j]-k[0]-t)<12; jb=near(t+300); okb=np.abs(k[1][jb]-k[0]-t-300)<12
            o[ARM[a]+str(g+1)]=(A[0][ok],A[1][j[ok]],okb.sum()/ok.sum(),t,ok.mean())
    return o
if __name__=='__main__':
    fg,ax=plt.subplots(4,4,figsize=(18,14)); b=np.geomspace(4,400,60)
    for r,c in((224457,'C0'),(224450,'C1')):
        d=pd.read_parquet(H+f'red/wall_{r}.parquet'); S=sums(d); q=d.q.iloc[0]
        for x,(k,s) in zip(ax.flat,S.items()): x.step(b[:-1],np.histogram(s[0]+s[1],b)[0]/q,where='post',color=c,label=f'{r} acc {s[2]:.2f} t {s[3]:.0f} pair {s[4]:.2f}'); x.set(xscale='log',yscale='log',title=k); x.legend(fontsize=7); x.grid(alpha=.3)
    fg.tight_layout(); fg.savefig('/tmp/w.png',dpi=55)
