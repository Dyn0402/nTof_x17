"""EM fit per bar, fitted on odd run blocks (also even, for the error), tested on even ones"""
import sys,json,numpy as np,pandas as pd,wallbar as wb
SIG=dict(A=13.13,B=14.82,C=14.38,D=12.39)
def sel(a):
    d=pd.read_parquet(f't_{a}.parquet'); d['vw']=d.v+92.4*d.ty
    d=d[np.isfinite(d.a1*d.a2)&(d.sat==0)&d.plas&(d.ms>10)&(d.v.abs()<165)&(d.vw.abs()<240)&(d.a1>1)&(d.a2>1)].reset_index(drop=True); r=np.sort(d.run.unique()); d['blk']=d.run.map({x:i for i,x in enumerate(r)}); return d
def wls(X,y,w): A=X.T@(X*w[:,None]); return np.linalg.solve(A,X.T@(w*y))
def fit(d,a,n_it=40,sig=None):
    R=[]
    for g in range(4):
        q=d[d.grp==g]; 
        if len(q)>250000: q=q.sample(250000,random_state=1)
        v=q.vw.to_numpy(float);lr=np.log(q.a1/q.a2).to_numpy(float);dt=(q.t1-q.t2).to_numpy(float);x1,x2=q.a1.to_numpy(float)**-.5,q.a2.to_numpy(float)**-.5;r=q.run.to_numpy(float)-120; s=sig or SIG[a]
        W=wb.weights(q.uw,q.grp,s); o=np.ones(len(q)); med=np.median(lr); med_t=np.median(dt); b=np.zeros((4,2)); b[:,0]=[np.average(lr,weights=W[:,i]*(abs(lr-med)<.8)) for i in range(4)]; b[:,1]=np.sign(np.corrcoef(v,lr)[0,1])*.002; tau=np.full(4,.15); dr=0.
        A0=np.stack([W*(1.),W*v[:,None]],0); pt,rt=np.polyfit(v[abs(dt-med_t)<6],dt[abs(dt-med_t)<6],1); c=np.full(4,rt); sl=pt; rho=1.5; fc=.7; fo=.05
        for it in range(n_it):
            y=lr-dr*r
            L=np.stack([W[:,i]*np.exp(-.5*((y-b[i,0]-b[i,1]*v)/tau[i])**2)/tau[i]/2.507 for i in range(4)],1); K=np.stack([fc*np.exp(-.5*((dt-c[i]-sl*v)/rho)**2)/rho/2.507 for i in range(4)],1); T=K+(1-fc)/60
            J=L*T; bg=fo/3./60; tot=(1-fo)*J.sum(1)+bg; P=(1-fo)*J/tot[:,None]; fo=float(np.clip(1-P.sum(1).mean(),.001,.3)); Pt=P*K/T; fc=float(Pt.sum()/P.sum())
            res=0;ww=0; ms=np.average(b[:,1],weights=P.sum(0)); mt=np.average(tau**2,weights=P.sum(0))
            for i in range(4):   # slope and width of a bar with few tracks are pulled to the group mean (prior worth 2000 tracks)
                p=P[:,i]; X=np.stack([o,v],1); M=X.T@(X*p[:,None]); Y=X.T@(p*y); lamb=2000*v.var(); M[1,1]+=lamb; Y[1]+=lamb*ms; b[i]=np.linalg.solve(M,Y); e=y-X@b[i]; tau[i]=np.sqrt(((p*e*e).sum()+2000*mt)/(p.sum()+2000)); res=res+p*(lr-X@b[i])/tau[i]**2; ww=ww+p/tau[i]**2
            rr=r-np.average(r,weights=ww); dr=float((res*rr).sum()/(ww*rr*rr).sum())
            for i in range(4): c[i]=(Pt[:,i]*(dt-sl*v)).sum()/Pt[:,i].sum()
            wt=Pt.sum(1); e=(Pt*(dt[:,None]-c)).sum(1)/np.maximum(wt,1e-12); vm=np.average(v,weights=wt); sl=(wt*(v-vm)*(e-np.average(e,weights=wt))).sum()/(wt*(v-vm)**2).sum(); rho=np.sqrt((Pt*(dt[:,None]-c-sl*v[:,None])**2).sum()/Pt.sum())
        LL=float(np.log(tot).mean())
        n=(P.sum(0))
        for i in range(4): R.append(dict(arm=a,grp=g,bar=i,u_centre=-212.5+100*g+25*i,n_eff=int(n[i]),lr0=b[i,0],lr_slope=b[i,1],lr_rms=tau[i],dt0=c[i],dt_slope=sl,dt_rms=rho,dt_core=fc,LL=LL,lr_drift=dr,sigma_u=s,outl=fo))
    return pd.DataFrame(R)
def rs(x): x=x[np.isfinite(x)]; return 1.4826*np.median(abs(x-np.median(x)))
def old(d,cal,test):
    out={}
    for est in ('lr','dt'):
        y=np.log(d.a1/d.a2) if est=='lr' else d.t1-d.t2; v=np.full(len(d),np.nan); s=np.zeros(len(d))
        for g in range(4):
            m=(d.grp==g).to_numpy(); x,yy=d.vw[m&cal].to_numpy(float),y[m&cal].to_numpy(float); k=np.ones(len(x),bool)
            for _ in range(10): b,a=np.polyfit(x[k],yy[k],1); r=yy-a-b*x; k=abs(r)<2.5*rs(r[k])
            v[m]=(y[m]-a)/b
        out[est]=v
    return out
if __name__=='__main__':
    TT=[];RR=[]
    for a in 'ABCD':
        d=sel(a); odd=(d.blk%2==1).to_numpy(); T=fit(d[odd],a); E=fit(d[~odd],a); T['lr0_even']=E.lr0; T['lr_slope_even']=E.lr_slope; T['dt0_even']=E.dt0; TT.append(T); pd.concat(TT).to_csv('wall_bars_odd.csv',index=False)
        t=~odd; te=d[t]; o=old(d,odd,t); est={'group light':o['lr'][t],'group time':o['dt'][t]}
        A=(T,a,te.grp,te.a1,te.a2,te.t1,te.t2,te.run)
        for nm,kw in {'bar light':dict(u=te.uw,time=False),'bar time':dict(u=te.uw,light=False),'bar both':dict(u=te.uw),'notrack light':dict(time=False),'notrack both':{}}.items(): est[nm],err,p=wb.position(*A,**kw)
        db=abs(((te.uw+225)%25)-12.5).to_numpy(); G=te.grp.to_numpy()
        for nm,v in est.items():
            x=v-te.vw.to_numpy(); f=lambda m:round(rs(x[m]),1); al=np.ones(len(x),bool); q=x[np.isfinite(x)]
            RR.append(dict(arm=a,est=nm,n=len(q),err=f(al),inside=f(db<4),edge=f(db>9),rms68=round((np.quantile(q,.84)-np.quantile(q,.16))/2,1),bias=round(np.median(q),1),out150=round(np.mean(abs(q)>150),3),**{f'g{g+1}':f(G==g) for g in range(4)}))
        print(pd.DataFrame(RR)[-7:].to_string(),flush=True); print(T.assign(d_lr0=T.lr0_even-T.lr0)[['grp','bar','n_eff','lr0','d_lr0','lr_slope','lr_slope_even','lr_rms','dt0','dt_slope','dt_rms','dt_core','lr_drift','outl']].round(4).to_string(),flush=True)
    pd.DataFrame(RR).to_csv('error_table.csv',index=False)
