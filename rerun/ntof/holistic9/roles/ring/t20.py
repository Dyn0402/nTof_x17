from t1 import *; import subprocess,sys as _s; from scipy.optimize import minimize; from scipy.stats import poisson
if 'gen' in _s.argv:
    for smp in ('r2','u2'):
        s=open('m1.py').read().replace("mod.parquet",f"flat_{smp}.parquet").replace("exec(s,g)","s=s.replace('ok&=np.abs(T)','T=(rng.random(T.shape)-.5)*.999*np.where(np.abs(T).max(1)<9,1,1)[:,None] if q==1 else T; ok&=np.abs(T)'); assert 'q==1' in s; exec(s,g)",1)
        if smp!='r2': s=s.replace('sim/r2_*_n.txt','sim/u2_*_n.txt').replace("q=inspect.getsource(M.model)","q=inspect.getsource(M.model).replace('r2_*','u2_*')")
        open(f'_f_{smp}.py','w').write(s); print(subprocess.call([_s.executable,f'_f_{smp}.py'],stdout=subprocess.DEVNULL))
L=lambda f:pd.read_parquet(f).assign(a2l=lambda m:np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]))
w=data(); w['vy']=w.Vy+35; w=w[~w.gr].copy(); w['a2l']=w.arm2; s=cx(); BC=[0,15,30,45,60,80,110,300]; BH=[0,20,45,80,300]; RG=((0,20),(20,60),(60,100),(100,150)); OTH=np.array([1.4+2.0*0+0,3.2,.5,1.8])
sel=lambda q:(q.c1.abs()<20)&(q.h1.abs()<60); H=lambda q,W,k:np.histogram2d(q.c2.abs()[k],(q.h2-q.h1).abs()[k],(BC,BH),weights=W[k])[0]; z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b)
UNR=np.array([2.03,3.66,.82,.07]) # unrelated pairs, neigh
for sm in ('r2','u2'):
    for f in ('1.0','1.5'):
        m,u=L(f'scan_{sm}_{f}.parquet'),L(f'flat_{sm}.parquet')
        for q in (m,u): q['w']=q.w.astype(float)
        fr=m.w.sum()/u.w.sum(); u['w']=u.w*fr
        for arms in ('ACD','D','A','C'):
            ka=lambda q:sel(q)&q.a2l.isin(list(arms)); d=H(w,w.dl*0+1,ka(w)); a,b,o=H(m,m.w,ka(m)),H(u,u.w,ka(u)),H(s,s.w,ka(s)); mu=lambda p:abs(p[0])*((1-p[1])*a+p[1]*b)+o+.02
            r=minimize(lambda p:-poisson.logpmf(d,mu(p)).sum()+1e6*max(0,-p[1],p[1]-1),[1.2,.1],method='Nelder-Mead'); n,t=r.x; best=-r.fun; tt=[x for x in np.linspace(0,1,101) if max(poisson.logpmf(d,mu((y,x))).sum() for y in np.linspace(.8*n,1.2*n,41))>best-.5]
            R=lambda q:np.array([q.w[z(q,*g)&q.a2l.isin(list(arms))].sum() for g in RG]); dd=[int(z(w[w.a2l.isin(list(arms))],*g).sum()) for g in RG]; print(sm,f,arms,'n %.2f t %.2f [%.2f %.2f] chi2 %.0f/26'%(n,t,min(tt),max(tt),((d-mu(r.x))**2/mu(r.x)).sum()),'rings data',dd,'G4',R(m).round(1),'pred',(n*((1-t)*R(m)+t*R(u))+R(s)).round(1))
        # rings alone, all arms, same n,t
        dd=np.array([z(w,*g).sum() for g in RG]); A,Bf=[np.array([q.w[z(q,*g)].sum() for g in RG]) for q in (m,u)]; O_=np.array([1.4,3.2,.5,1.8])
        ll=lambda n,t:poisson.logpmf(dd,n*((1-t)*A+t*Bf)+O_).sum(); G=[(ll(n,t),n,t) for n in np.linspace(.7,2,131) for t in np.linspace(0,1,101)]; b=max(G); ok=[g for g in G if g[0]>b[0]-1.15]; print('   RINGS alone: n %.2f t %.2f; 68%% region n %.2f-%.2f t %.2f-%.2f; pred'%(b[1],b[2],min(g[1] for g in ok),max(g[1] for g in ok),min(g[2] for g in ok),max(g[2] for g in ok)),(b[1]*((1-b[2])*A+b[2]*Bf)+O_).round(1),'data',dd,'G4+other',(A+O_).round(1),'random-slope shape',Bf.round(1),'lnL - (n free,t=0) %.1f'%(b[0]-max(ll(n,0) for n in np.linspace(.7,2,131))),'chi2 %.1f'%(((dd-(b[1]*((1-b[2])*A+b[2]*Bf)+O_))**2/dd).sum()))
