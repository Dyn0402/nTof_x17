"""r2/cross_rand.py -- different-chamber pairs under the frozen signal cuts of c2.py, with randoms made from a triggered single and a MEASURED off-time track (silent arm, tb 200-560 ns) at the measured rate.  Randoms in D: rate and geometry of the A / C randoms (assumption)."""
import sys; sys.argv=['c2.py','both']; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from c2 import *
G=['p0_x','p0_y','p0_z','d_x','d_y','d_z']; Al=load(['track_id']+G,arms='AC',lo=8.); Al['arm']=Al.arm.astype(str); rng=np.random.default_rng(8)
def rnd(f,lo,hi): r=pd.read_parquet(f,columns=['ev','arm','track_id','tb','ms']); r=r[r.tb.between(200,560)&(r.ms>=lo)&(r.ms<hi)]; return r.merge(Al[['ev','arm','track_id']+G],on=['ev','arm','track_id'])
N1=pd.read_csv('r2/own_rand_n.csv'); N2=pd.read_csv('r2/rand_n.csv'); C2=pd.read_csv('cross_counts_both.csv'); O=[]
P=lambda q,k:q[G[:3]].to_numpy(float)[k]
def Dv(q,k,p): d=q[G[3:]].to_numpy(float)[k]; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((p*d).sum(1))[:,None]
def mk(x,y,n=300000):
    i,j=rng.integers(len(x),size=n),rng.integers(len(y),size=n); P1,P2=P(x,i),P(y,j); doca,V,b=lines(P1,Dv(x,i,P1),P2,Dv(y,j,P2)); w=V-CAP; return pd.DataFrame(dict(dt=0.,doca=doca,open=np.degrees(np.arccos(np.clip(b,-1,1))),vax=np.linalg.norm(w-(w@AX)[:,None]*AX,axis=1),vy=V[:,1]))
def sb(d): return base(d)&(d.doca<20)&d.vax.between(30,60)&((d.vy-CAP[1]).abs()<45)
k=K[K.pair=='AC']; tf=sig(k).sum()/sb(k).sum(); et=tf*np.sqrt(1/sig(k).sum()+1/sb(k).sum())
for lo,hi in ((8,12),(12,25),(25,76)):
    r=rnd('r2/rand_tracks.parquet' if lo==25 else 'r2/own_rand.parquet',lo,hi); rho={}
    for a in 'AC':
        n=N2[N2.K==a].n.sum() if lo==25 else N1[(N1.K==a)&N1.b.isin([0,1] if lo==8 else [2,3,4,5])].n.sum(); rho[a]=(r.arm==a).sum()/360/n
    for p in (('AC',) if lo<25 else ('AC','AD','CD')):
        s={x:S[(S.arm==x)&(S.ms>=lo)&(S.ms<hi)] for x in p}; nn={x:((T.arm==x)&(T.ms>=lo)&(T.ms<hi)).sum() for x in p}; m={}; parts=[]
        for rx,sx in ((p[0],p[1]),(p[1],p[0])):      # random track in rx, triggered track in sx
            if rx=='D': continue
            q=mk(s[sx],r[r.arm==rx]); w=nn[sx]*rho[rx]*285/len(q); parts.append((q,w)); 
        if 'D' in p: q,w=parts[0]; parts.append((q,nn[p[0]]*rho[p[0]]*285/len(q)))
        val=lambda f:sum(f(q).sum()*w for q,w in parts); j=J[(J.pair==p)&(J.ms>=lo)&(J.ms<hi)]; c=C2[(C2.pair==p)&(C2.lo==lo)&(C2.cut=='signal')].iloc[0]
        for lab,ex in (('signal',lambda d:d.open>0),('>109',lambda d:d.open>109),('109-150',lambda d:d.open.between(109,150))):
            n=(sig(j)&ex(j)).sum(); ra=val(lambda d:sig(d)&ex(d)); th=0.; eth=0.
            if p=='AC': z=(sb(j)&ex(j)).sum(); th=(z-val(lambda d:sb(d)&ex(d)))*tf; eth=np.hypot(z**.5*tf,th*et/tf)
            O.append(dict(pair=p,lo=lo,hi=hi,cut=lab,data=n,random=ra,through=th,e_th=eth,total=ra+th,excess=n-ra-th,err=np.sqrt(n+eth**2+(.2*ra)**2),per1e5=(n-ra-th)/(nn[p[0]]+nn[p[1]])*1e5,e1e5=np.sqrt(n+eth**2+(.2*ra)**2)/(nn[p[0]]+nn[p[1]])*1e5))
O=pd.DataFrame(O); print(O.round(2).to_string()); O.to_csv('r2/cross_rand.csv',index=False)
