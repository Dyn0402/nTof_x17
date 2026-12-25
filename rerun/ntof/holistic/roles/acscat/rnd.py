"""rnd.py -- random part of the A-C pairs with the MEASURED acceptance of |dt| < 150 ns (old track time) for off-time tracks, same frozen cuts; mixing = tracked trigger of one arm x off-time silent-arm track of the other arm.
rate: tracks per trigger and ns at tb 240-560 in arm K for triggers of the opposite arm; P(|dt|<150 | tb) from the same tracks against the t0 of triggered singles. -> rnd_mix_{win}.parquet, rnd.csv"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from lib import *; from cross_tab import lines,CAP,AX
W=[('8-12',8,12),('12-25',12,25),('25-76',25,76)]; G=['p0_x','p0_y','p0_z','d_x','d_y','d_z','x_t0','y_t0']; rng=np.random.default_rng(3); H9=H
A=load(['track_id']+G,arms='AC',lo=8.); A=A[A.ms<76]; A['arm']=A.arm.astype(str); A['t0']=(A.x_t0+A.y_t0)/2; A['sub_s']=A.subrun.astype(str); A['run_s']=A.run.astype(str)
R=pd.concat([pd.read_parquet(H9+'r2/own_rand.parquet'),pd.read_parquet(H9+'r2/rand_tracks.parquet')],ignore_index=True)[['ev','arm','track_id','tb','a']].drop_duplicates(['ev','arm','track_id']); R['arm']=R.arm.astype(str); R=R.merge(A[['ev','arm','track_id','ms','t0']+G],on=['ev','arm','track_id'])
N=pd.concat([pd.read_csv(H9+'r2/own_rand_n.csv').assign(w=lambda d:np.where(d.b<2,'8-12','12-25')),pd.read_csv(H9+'r2/rand_n.csv').assign(w='25-76')]).groupby(['w','K','trg']).n.sum()
# tracked events of arm x whose own arm triggered (own_n.csv: ntr>=1)
ON=pd.read_csv(H9+'r2/own_n.csv'); ON=ON[ON.ntr>=1]; bw={0:'8-12',1:'8-12',2:'12-25',3:'12-25',4:'12-25',5:'12-25'}; ON['w']=ON.b.map(bw).fillna('25-76'); NT=ON.groupby(['w','K']).n.sum()
P=lambda q,k:q[G[:3]].to_numpy(float)[k]
def Dv(q,k,p): d=q[G[3:6]].to_numpy(float)[k]; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((p*d).sum(1))[:,None]
O=[]
for w,lo,hi in W:
    M=[]
    for K,X in (('A','C'),('C','A')):       # random in K, triggered track in X
        r=R[(R.arm==K)&(R.a==X)&(R.ms>=lo)&(R.ms<hi)]; s=A[(A.arm==X)&(A.ms>=lo)&(A.ms<hi)]; n=N[w,K,X]; off=r.tb.between(240,560); rho=off.sum()/320/n
        ts=rng.choice(s.t0.to_numpy(),len(r)); dt=r.t0.to_numpy()-ts; ok=abs(dt)<150; e=np.arange(-240,641,80.); c=np.digitize(r.tb,e)-1; p=np.array([ok[c==i].mean() if (c==i).sum()>20 else 0 for i in range(len(e)-1)]); W_=(p*80).sum()
        dens=np.array([(c==i).sum()/80/n for i in range(len(e)-1)])/rho; Weff=(p*80*np.where(e[:-1]>=240,dens,np.minimum(dens,1))).sum()
        # rate per triggered tracked event; mixing with all off-time tracks weighted by the acceptance
        o=r[off]; m=400000; i,j=rng.integers(len(s),size=m),rng.integers(len(o),size=m); P1,P2=P(s,i),P(o,j); D1,D2=Dv(s,i,P1),Dv(o,j,P2); doca,V,b=lines(P1,D1,P2,D2); v=V-CAP
        q=pd.DataFrame(dict(doca=doca,open=np.degrees(np.arccos(np.clip(b,-1,1))),vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1),vy=V[:,1])); q=q[(q.doca<20)&((q.vy-CAP[1]).abs()<45)&(q.vax<60)]; q['w']=NT[w,X]*rho*Weff/m; q['w_off']=NT[w,X]*rho*(p*dens*80)[e[:-1]>=240].sum()/m; q['K']=K; q['n_off']=len(o); M.append(q)
        print(w,'random in',K,'rate/100ns %.1fe-5'%(rho*1e7),'+-%.1f'%(1e7*rho/off.sum()**.5),'P(|dt|<150|tb)',p.round(2),'density/flat',dens.round(2),'eff width %.0f ns (%.0f if flat everywhere)'%(Weff,W_),'tracked',NT[w,X],'(pairs used',((A.arm==X)&(A.ms>=lo)&(A.ms<hi)).sum(),'tracks)')
    M=pd.concat(M); M.to_parquet(f'rnd_mix_{w}.parquet'); s=M.vax<20; b=M.vax>30
    for nm,z in (('signal',s),('sig109-150',s&M.open.between(109,150)),('sig150-160',s&M.open.between(150,160)),('sig160-180',s&(M.open>160)),('sideband',b)): O.append(dict(win=w,cls=nm,random=M.w[z].sum(),random_tb240=M.w_off[z].sum()))
O=pd.DataFrame(O); one=pd.read_parquet('one.parquet'); J=pd.read_parquet('ac.parquet')
def cnt(d,w,c): z=d[d.win==w]; return z[z.cls==c] if c!='signal' else z[z.sig]
O['data_all']=[len(cnt(J,a,b)) for a,b in zip(O.win,O.cls)]; O['data_1wall']=[len(cnt(one,a,b)) for a,b in zip(O.win,O.cls)]; O['data_tb240']=[(cnt(one,a,b).tb>=240).sum() for a,b in zip(O.win,O.cls)]; O.to_csv('rnd.csv',index=False); print(O.round(1).to_string(index=False)); print(O.groupby('cls').sum(numeric_only=True).round(1))
