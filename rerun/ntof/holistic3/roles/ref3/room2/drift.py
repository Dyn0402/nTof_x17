"""drift.py -- scale and baseline of every bar in 5 time bins after the flash. (a) 2.223 MeV line template + two exponentials, 1.1-3 MeV, scale only; (b) data against the same bar at 7-12 ms: scale g and shift s [mV] together, 0.6-3 MeV, plus a free smooth part; (c) B4C 478 keV step, scale only; (d) production run at 20-32 ms. -> drift.csv"""
from dm import *; from scipy.optimize import minimize
RN=dict(RUN,prod=224570); TB=[1.0079,2,4,7,12,19.95,32]; rng=np.random.default_rng(3); al=lambda q,e:np.maximum(ll.light(np.concatenate([ll.bars(ll.sim(k)[0],emin=e) for k in q])),1e-3); hy=rng.choice(al(('h_plas','h_liq','h_board','h_near'),.3),120000,replace=False); bc=al(('b_cap',),.05); zh=rng.normal(size=len(hy)); zb=rng.normal(size=len(bc)); rows=[]
def line(y,L,z,b,k0,c,lo,hi,ta,step):
    q=smear(L,z,P.a[b],P.b[b]); o=[]
    for g in np.linspace(.86,1.16,61):
        u,v=np.searchsorted(AE,mv(np.array([lo,hi]),k0*g,c)); v=u+(v-u)//step*step; ed=AE[u:v+1:step]; d=np.add.reduceat(y[u:v],np.arange(0,v-u,step)); e=np.sqrt(ed[1:]*ed[:-1])/k0; X=[np.histogram(mv(q,k0*g,c),ed)[0].astype(float)]+[np.diff(ed)*np.exp(-e/t) for t in ta]; co,c2=nnls2(d,d+(.015*d)**2+1,X); o.append((c2/max(len(d)-len(X)-1,1),g,c2))
    m=min(o); a=np.array(o); w=a[a[:,2]<m[2]+max(m[0],1)][:,1]; return m[1],max((w.max()-w.min())/2,.0025),m[0]
def rel(y,r,b,k0):
    A=AE; R=np.r_[0,np.cumsum(r)]; ed=np.geomspace(.6*k0,3*k0,45); d=np.diff(np.interp(ed,A,np.r_[0,np.cumsum(y)])); e=np.sqrt(ed[1:]*ed[:-1])/k0; vr=np.diff(np.interp(ed,A,R)); S=d.sum()/vr.sum()
    def f(p,full=False):
        if not(.8<p[0]<1.25 and abs(p[1])<.3*k0): return 1e9
        t=np.diff(np.interp((ed-p[1])/p[0],A,R)); X=[t]+[np.diff(ed)*np.exp(-e/x) for x in(.4,2.)]; X+=[-x for x in X[1:]]; return nnls2(d,d+S*S*vr+(.015*d)**2+1,X)[1]
    q=min((minimize(f,[g,0.],method='Nelder-Mead',options=dict(initial_simplex=[[g,0],[g+.03,0],[g,.04*k0]],xatol=1e-4,fatol=.01)) for g in(.97,1.03)),key=lambda q:q.fun); return q.x[0],q.x[1]/k0,q.fun/39
for p,r in RN.items():
    Z=np.load(f'r_{r}.npz')
    for b in BARS:
        g=G[p,b]; k0=g*P.k[b]; c=P.c[b]*g; H=Z['H_'+b]; I=[H[np.searchsorted(TE,u):np.searchsorted(TE,v)].sum(0) for u,v in zip(TB[:-1],TB[1:])]
        for t in range(6 if p=='prod' else 5):
            d=dict(per=p,bar=b,t=t); d['a'],d['ea'],d['ca']=line(I[t],hy,zh,b,k0,c,1.1,3.,(.7,3.),4)
            if t<5 and t!=3: d['g'],d['s'],d['cg']=rel(I[t],I[3],b,k0)
            if p=='B4C' and b!='D2': d['b'],d['eb'],d['cb']=line(I[t],bc,zb,b,k0,c,.2,.42,(.15,1.),2)
            rows.append(d)
R=pd.DataFrame(rows); R.to_csv('drift.csv',index=False); pd.set_option('display.width',220)
for p in RN:
    q=R[R.per==p]; ref=q[q.t==3].set_index('bar'); 
    for c,n in(('a','2.2 MeV scale / 7-12 ms'),('g','data shape scale / 7-12 ms'),('s','shift [MeV]'),('b','478 keV scale / 7-12 ms')):
        if q[c].isna().all(): continue
        m=q.pivot(index='bar',columns='t',values=c); m=m.div(ref[c],axis=0) if c in 'ab' else m; print(p,n.ljust(28),'mean',m.mean().round(3).tolist(),'rms',m.std().round(3).tolist(),'min',m.min().round(2).tolist(),'max',m.max().round(2).tolist())
