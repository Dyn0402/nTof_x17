from fit import *
m=pd.read_parquet('mu.parquet'); l=pd.read_parquet('late.parquet'); m['cos']=True; l['cos']=False
R=pd.read_parquet('ev.parquet',columns=['arm','cos','x_p0','y_p0','x_q_sum','y_q_sum','x_tan_theta','y_tan_theta'],filters=[('cos','==',False)]); R['l']=np.log((R.x_q_sum+R.y_q_sum)/np.sqrt(1+R.x_tan_theta**2+R.y_tan_theta**2)); R['c']=(R.x_p0//20)*1000+R.y_p0//20
G=R.groupby(['arm','c']).l.agg(['median','size']); G=G[G['size']>150]['median']
d=pd.concat([m,l]); d=d[(d.u>1785.14e6)&(d.u<1786.35e6)]; d['c']=(d.x_p0//20)*1000+d.y_p0//20; d['g']=G.reindex(pd.MultiIndex.from_arrays([d.arm,d.c])).values; d=d[d.g.notna()]; d['b']=(d.u//1800).astype(int)
def ser(z):
    o=z.groupby(['cos','b']).agg(u=('u','mean'),n=('u','size'),r=('r','median')).reset_index(); s=(z.r.quantile(.84)-z.r.quantile(.16))/2; o['e']=np.hypot(1.25*s/np.sqrt(o.n),.01); return o[o.n>=30]
rng0=7
def pack(z):
    q=ser(z); M=design(q,['P','Tm2','To','He']); return q,M
def both(z1,z2,lab):
    A=[pack(z) for z in (z1,z2)]; ub=np.unique(np.r_[A[0][0].b//12,A[1][0].b//12]); rng=np.random.default_rng(rng0); r=[scan(q,M) for q,M in A]; bs=[]
    for _ in range(80):
        n=np.bincount(rng.choice(len(ub),len(ub)),minlength=len(ub)); x=[]
        for q,M in A: s=scan(q,M,w=np.sqrt(n[np.searchsorted(ub,q.b//12)])/q.e.values+1e-9); x+=[s[1],s[2],s[3],np.log(s[3]*s[1])]
        bs.append(x)
    bs=np.array(bs); d=bs[:,3]-bs[:,7]; f=lambda i:(bs[:,i]*bs[:,i+2-0*i] if 0 else 0)
    L=lambda k,t,a:a*k/(k+1/t); l1=L(bs[:,0],bs[:,1],bs[:,2]);l2=L(bs[:,4],bs[:,5],bs[:,6])
    print(lab,'(k,T,A)',[(x[1],x[2],round(x[3],3)) for x in r],'ratio k*A (initial charging) %.2f [%.2f %.2f]'%(np.exp(np.log(r[0][3]*r[0][1])-np.log(r[1][3]*r[1][1])),*np.exp(np.quantile(d,[.16,.84]))),'P(ratio<1) %.2f'%(d<=0).mean(),'loss at full: %.3f+-%.3f / %.3f+-%.3f, diff %.3f+-%.3f'%(L(*r[0][1:4]),l1.std(),L(*r[1][1:4]),l2.std(),L(*r[0][1:4])-L(*r[1][1:4]),(l1-l2).std()),flush=True)
for a in 'ACD':
    z=d[d.arm==a]; q=z.g.quantile([1/3,2/3]).values; hi,lo=z[z.g>q[1]],z[z.g<q[0]]; print(a,'local gain ratio high/low third %.2f'%np.exp(hi.g.median()-lo.g.median())); both(hi,lo,' high/low gain'); c=z.x_p0.median(); both(z[z.x_p0>c],z[z.x_p0<=c],' x>/x<'); c=z.y_p0.median(); both(z[z.y_p0>c],z[z.y_p0<=c],' y>/y<')
