import json; from fit import *
TT=pd.read_csv('wall_bars_odd.csv'); OUT={}
def clipfit(X,y,n=6):
    k=np.ones(len(y),bool)
    for _ in range(n): b=np.linalg.lstsq(X[k],y[k],rcond=None)[0]; r=y-X@b; k=abs(r)<3*rs(r[k])
    return b,rs(r)
def jk(f,blk,n=10):
    a=np.array(f(np.ones(len(blk),bool))); J=np.array([f(blk%n!=i) for i in range(n)]); return a,np.sqrt((n-1)/n*((J-J.mean(0))**2).sum(0))
rng=np.random.default_rng(2)
for a in 'ABCD':
    d=sel(a); T=TT[TT.arm==a]; res={}
    for g in range(4):
        q=d[d.grp==g]; q=q[(q.n if 'n' in q else 1)==1] if False else q
        if len(q)>300000: q=q.sample(300000,random_state=3)
        w=wb.weights(q.uw,q.grp,SIG[a]); v=q.v.to_numpy(float); ty=q.ty.to_numpy(float); lr=np.log(q.a1/q.a2).to_numpy(float); cs=1/np.sqrt(1+q.tx.to_numpy(float)**2+ty**2); lg=np.log(np.sqrt(q.a1*q.a2)).to_numpy(float)+np.log(cs); blk=q.blk.to_numpy(); vw=q.vw.to_numpy(float)/100; oth=q.oth.to_numpy()
        lamf=lambda m:(lambda b:[b[5]/b[4]])(clipfit(np.c_[w,v,92.4*ty][m],lr[m])[0])
        cen=lambda m:(lambda b:[-b[4]/2/b[5]*100,b[5]])(clipfit(np.c_[w,vw,vw**2][m],lg[m])[0])
        L,eL=jk(lamf,blk); c,ec=jk(cen,blk); 
        if oth.sum()>3000: s=q.oth.to_numpy(); X=np.c_[w,vw,vw**2][s]; bb=clipfit(X,lg[s])[0]; co=-bb[4]/2/bb[5]*100
        else: co=np.nan
        gb,gs=clipfit(np.c_[w,vw**2],lg)
        cub=lambda m:(lambda b:[-b[5]/3/b[6]*100])(clipfit(np.c_[w,vw,vw**2,vw**3][m],lr[m])[0]); u3,e3=jk(cub,blk)
        res[g]=dict(lam=round(L[0],3),elam=round(eL[0],3),centre_sum=round(c[0],1),ec=round(ec[0],1),quad=round(c[1],3),centre_oth=round(co,1),centre_cubic=round(u3[0]),e_cub=round(e3[0]),lnG=gb[:4].round(3).tolist(),sG=round(gs,3))
        # accuracy of naming the bar without a track: toy from the table
        t=T[T.grp==g].sort_values('bar'); n=40000; b=rng.integers(0,4,n); vv=rng.choice(q.vw.to_numpy(float),n); A=lambda c:t[c].to_numpy(float); x=A('lr0')[b]+A('lr_slope')[b]*vv+A('lr_rms')[b]*rng.normal(size=n); core=rng.random(n)<A('dt_core')[b]; dt=np.where(core,A('dt0')[b]+A('dt_slope')[b]*vv+A('dt_rms')[b]*rng.normal(size=n),rng.uniform(-30,30,n)); lG=gb[:4][b]+gs*rng.normal(size=n)
        for nm,use in (('light',False),('light+time',True)):
            ve,e,p=wb.position(TT,a,np.full(n,g),np.exp(x/2),np.exp(-x/2),dt if use else None,0*dt,120)
            res[g]['acc '+nm]=round(np.mean(p.argmax(1)==b),3)
        p2=p*np.exp(-.5*((lG[:,None]-gb[:4])/gs)**2); res[g]['acc +sum']=round(np.mean(p2.argmax(1)==b),3)
    r=pd.DataFrame(res).T; print(a); print(r.to_string(),flush=True); OUT[a]=r.to_dict('index'); 
    for c,e in (('lam','elam'),('centre_sum','ec')): x=r[c].astype(float);y=r[e].astype(float);ww=1/y**2; print('  mean',c,round((x*ww).sum()/ww.sum(),3),'+-',round(ww.sum()**-.5,3),'chi2/3',round((((x-(x*ww).sum()/ww.sum())/y)**2).sum()/3,1))
    # early times
    d=pd.read_parquet(f't_{a}.parquet'); d['vw']=d.v+92.4*d.ty; d=d[(d.v.abs()<165)&d.plas]; o=[]
    for lo,hi in ((1,2),(2,3),(3,4),(4,6),(6,8),(8,12),(12,20),(20,40),(40,80)):
        q=d[(d.ms>=lo)&(d.ms<hi)]; k=np.isfinite(q.a1*q.a2)&(q.sat==0); s=q[k]; 
        if len(s)<100: continue
        v,e,p=wb.position(TT,a,s.grp,s.a1,s.a2,s.t1,s.t2,s.run,u=s.uw); v0,_,_=wb.position(TT,a,s.grp,s.a1,s.a2,s.t1,s.t2,s.run); x=v-s.vw; o.append(dict(ms=f'{lo}-{hi}',n=len(s),err=round(rs(x.to_numpy()),1),bias=round(x.median(),1),notrack=round(rs((v0-s.vw).to_numpy()),1),both=round(k.mean(),3),nlit=round(s.nlit.mean(),2),noff=round(q.noff.mean(),3)))
    print(pd.DataFrame(o).to_string(index=False),flush=True); OUT[a+'_time']=o
json.dump(OUT,open('use.json','w'),default=float,indent=0)
