from t1 import *; from scipy.optimize import minimize; from scipy.stats import poisson
w=data(); w['vy']=w.Vy+35; w=w[~w.gr].copy(); w['a2l']=w.arm2; s=cx(); BC=[0,15,30,45,60,80,110,300]; BH=[0,20,45,80,300]; RG=((0,20),(20,60),(60,150))
sel=lambda q:(q.c1.abs()<20)&(q.h1.abs()<60); H=lambda q,W,k:np.histogram2d(q.c2.abs()[k],(q.h2-q.h1).abs()[k],(BC,BH),weights=W[k])[0]; z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b)
E=[0,.9,1.5,30]
for sm,f in (('r2',1.),('u2',1.),('r2',1.5),('u2',1.5)):
    m=pd.read_parquet(f'scan_{sm}_{f}.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); m['e']=np.digitize(m.ke2,E)-1; o=[]
    for arms in ('A','C','D','ACD'):
        ka=lambda q:sel(q)&q.a2l.isin(list(arms)); d=H(w,w.dl*0+1,ka(w)); T=[H(m,m.w,ka(m)&(m.e==i)) for i in range(3)]; b=H(s,s.w,ka(s)); nl=lambda p:-poisson.logpmf(d,np.maximum(sum(abs(x)*t for x,t in zip(p,T))+b,.02)).sum(); fl=lambda p:-poisson.logpmf(d,np.maximum(sum(abs(x)*t for x,t in zip(p,T))+b+abs(p[3])*FT,.02)).sum()
        FT=np.outer(np.diff(BC)*(BC[-1]>0),np.diff(BH)).astype(float); FT[-1]*=.35; FT[:,-1]*=.35; FT/=FT.sum()
        r=minimize(nl,[1,1,1],method='Nelder-Mead',options=dict(maxiter=4000)); r1=minimize(lambda p:nl([p[0]]*3),[1.],method='Nelder-Mead'); r2=minimize(lambda p:fl([p[0]]*3+[p[1]]),[1.,20.],method='Nelder-Mead'); mu=sum(abs(x)*t for x,t in zip(r.x,T))+b; mu2=abs(r2.x[0])*sum(T)+b+abs(r2.x[1])*FT
        c2=lambda q:((d-q)**2/np.maximum(q,1)).sum(); print(sm,f,arms,'n',int(d.sum()),'one factor %.2f lnL %.1f chi2 %.0f/27'%(r1.x[0],-r1.fun,c2(r1.x[0]*sum(T)+b)),'| soft/mid/hard',np.abs(r.x).round(2),'lnL %.1f chi2 %.0f/25'%(-r.fun,c2(mu)),'| factor + flat component',np.abs(r2.x).round(2),'lnL %.1f chi2 %.0f/26'%(-r2.fun,c2(mu2)))
        if arms=='ACD': 
            x=np.abs(r.x); print('   rings A C D: data',[int(z(w[w.a2l!='B'],a,b).sum()) for a,b in RG],'raw',[round(m.w[z(m,a,b)&(m.a2l!='B')].sum(),1) for a,b in RG],'soft fit',[round((m.w*x[m.e])[z(m,a,b)&(m.a2l!='B')].sum(),1) for a,b in RG])
m=pd.read_parquet('scan_u2_1.0.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); from t9q import wq
print('wall signal: quantiles 25/50/75 by |c2| (0-45, 45-300), c1<20')
for l in 'ACD':
    for a,b in ((0,45),(45,300)):
        k=(w.a2l==l)&(w.c1.abs()<20)&w.c2.abs().between(a,b); g=(m.a2l==l)&(m.c1.abs()<20)&m.c2.abs().between(a,b)&m.own2.notna(); print(l,a,b,'data mV',w.mv2[k].quantile([.25,.5,.75]).round(0).tolist(),'Geant4 MeV in wall',wq(m.own2[g].to_numpy(float),m.w[g].to_numpy(float),(.25,.5,.75)),'soft only (<.9)',wq(m.own2[g&(m.ke2<.9)].to_numpy(float),m.w[g&(m.ke2<.9)].to_numpy(float),(.25,.5,.75)))
