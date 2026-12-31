"""sep2.py -- distance of second tracks after 25 ms, corrected version of page5/septest.py.  Changes: (1) X-ray points with f < cut have their own shape and the scale (data/simulated points with f>=.85, no double subtraction);
(2) error of the simulated shape: bootstrap of the 6.5 M decays without the sheet, events of the 'near' part, digitised pairs; (3) optional births of 12B reweighted to the turned beam; (4) cut on f as a parameter; (5) unrelated tracks +-10 % as one common error; full covariance. -> separation2.csv, sep_fits.csv"""
import os,sys; HERE=os.path.dirname(os.path.abspath(__file__)); os.environ['EAR2_OLD_BEAM']='0'; os.chdir('/media/ucla/work/ntof_pass2/holistic3/second'); sys.path.insert(0,'.')
from lib2 import *; sys.path.insert(0,W2+'holistic2/geant'); import truth2 as T2
SQ=np.array([0,12,24,40,60,80,120,180,1e4]); BF=np.array([0,24,40,60,80,120,180,400.]); w='w_10.9_7'; XS={'A':(.83,.12),'C':(.56,.12)}; KE={'A':.83,'C':.74}
P=pd.read_parquet('sim_pairs.parquet'); Q=pd.read_parquet('simold_pairs.parquet'); TN=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); O=pd.read_csv('norm.csv').set_index(['arm','half']); D=pd.read_parquet('pairs_beam.parquet'); D=D[D.kept]; M=pd.read_parquet('pairs_off.parquet'); M=M[M.kept]; Rn=pd.read_parquet('rand.parquet'); BE=pd.read_csv('bench_own.csv')
for d in (D,M): d['fm']=d[['f_min1','f_min2']].max(axis=1)
for d in (P,Q): d['fm']=d[['f1','f2']].max(axis=1)
def beamw():
    from sept26_prelim_analysis import capsule_b12_fit as BF_; return BF_
c_=HERE+'/ev12.parquet'
if not os.path.exists(c_): E=pd.concat([T2.one((i+1000*s,S+f'wr/n12_{i}_arms.parquet'))[2].assign(seed=s,file=i) for s in range(6) for i in range(13)]); E.to_parquet(c_)
E=pd.read_parquet(c_); E['w0']=1.; E['w1']=1.
try:
    B_=beamw(); AX=(-14.78,-9.51)
    def dens(old,p): B_.beam.cache_clear(); B_.OLD_BEAM=old; r=B_.dens(E.x.to_numpy(float)-AX[0]-p[0],E.z.to_numpy(float)-AX[1]-p[1]); B_.beam.cache_clear(); return r
    o,n=dens(True,(10.9,7.0)),dens(False,(7.9,6.1)); v=n/np.maximum(o,o.max()*1e-3); E['w1']=np.clip(v/v.mean(),0,8); print('beam weights ok, spread',np.percentile(E.w1,[1,16,50,84,99]).round(2))
except Exception as e: print('no beam weights:',repr(e))
rng=np.random.default_rng(3); NB=400; bt=rng.poisson(1,(NB,13*997)); bt[0]=1; E['g']=E.file*997+E.event%997; out=[];fits=[]
def run(a,T,bw,xs=True,half=None):
    e=E[E.arm==G4[a]]; W=e[bw].to_numpy(); c=lambda m,v=1.:np.bincount(e.g[m],W[m]*v,13*997); pr=(e.kind=='pair').to_numpy(); b=np.digitize(e.s.fillna(0),SQ)-1; n=bt@c(np.ones(len(e),bool)); H=np.stack([bt@c(pr&(b==k)) for k in range(8)],1)/n[:,None]; nr=(bt@c((e.kind=='near').to_numpy()))/n; xr=(bt@c(e.xr.to_numpy(bool)))/n
    t=TN[TN.arm==G4[a]]; tw=t[w]; m=t.kind=='pair'; h0=np.histogram(t.s[m],SQ,weights=tw[m])[0]/tw.sum(); n0=tw[t.kind=='near'].sum()/tw.sum(); x0=tw[t.xr].sum()/tw.sum()
    q=P[(P.arm==a)&(P.kind=='pair')&(P.fm<T)&P.s.notna()]; R=np.zeros((8,7)); R2=R.copy(); i=np.clip(np.digitize(q.s,SQ)-1,0,7); j=np.digitize(q['sep'],BF)-1; ok=(j>=0)&(j<7); np.add.at(R,(i[ok],j[ok]),q.w[ok]); np.add.at(R2,(i[ok],j[ok]),q.w[ok]**2); r=(H/h0); pa=r@R; V=np.cov(pa[1:].T)+np.diag((r[0]**2)@R2)
    z=Q[(Q.arm==a)&(Q.fm<T)]; k=nr[0]/n0; ne=k*np.histogram(z['sep'],BF,weights=z.w)[0]; V+=np.diag(k*k*np.histogram(z['sep'],BF,weights=z.w**2)[0])
    z=P[(P.arm==a)&(P.kind=='xray')&(P.fm<T)]; s,es=XS[a] if xs else (.4,.3); k=s*xr[0]/x0; X=k*np.histogram(z['sep'],BF,weights=z.w)[0]; V+=np.diag(k*k*np.histogram(z['sep'],BF,weights=z.w**2)[0])+np.outer(X,X)*(es/s)**2
    fa=np.zeros(7)
    if a=='C': z=pd.read_csv('s9_tracks.csv'); z=z[(z.arm=='C')&(z.k==1)] if len(z[(z.arm=='C')&(z.k==1)])>5 else z[z.arm=='C']; hh=np.histogram(z.s,BF)[0]; fa=22.3*hh/hh.sum()*nr[0]*0+22.3*hh/hh.sum(); V+=np.diag((fa*.5)**2)
    m_=pa[0]+ne+X+fa; g=np.r_[0,0,1,1,2,3,3]; fe=np.r_[.1,(BE[BE.arm==a].err/BE[BE.arm==a].factor).to_numpy()]; grp=[0,1,2,2,3,4,4]
    for G in range(5): d=np.where(np.array(grp)==G,fe[G],0)*(pa[0]+ne); V+=np.outer(d,d)
    V+=np.outer(m_,m_)*.045**2
    # data
    h_=(lambda z:z if half is None else z[z.nrun%4//2==half]); d=h_(D[(D.arm==a)&(D.fm<T)]); N=O.N[a,'all']*(1 if half is None else len(h_(D[D.arm==a]))/len(D[D.arm==a])); sd=np.histogram(d['sep'],BF)[0]; one=D[D.arm==a]; rr=Rn[Rn.arm==a]; fT=(rr.f_min<T).mean(); rr=rr[rr.f_min<T]; gg=np.random.default_rng(1); i=gg.integers(0,len(one),200000); j=gg.integers(0,len(rr),200000); s_=np.maximum(abs(one.x1.to_numpy()[i]-rr.x.to_numpy()[j]),abs(one.y1.to_numpy()[i]-rr.y.to_numpy()[j])); u=np.histogram(s_,BF)[0]/2e5*KE[a]*O['rand'][a,'all']*fT
    mo=M[M.arm==a]; cs=.005*O['per1e5'][a,'off']*np.histogram(mo['sep'][mo.fm<T],BF)[0]/len(mo); y=1e5*sd/N-u-cs; Vd=np.diag(1e10*sd/N**2)+np.outer(u,u)*.01; return y,Vd,m_,V,dict(pairs=pa[0],near=ne,xray=X,false=fa,unrel=u)
if __name__=='__main__':
    for T in (.85,.75,.70):
        for bw in ('w0','w1'):
            for a in 'AC':
                y,Vd,m,V,p=run(a,T,bw); C=np.linalg.inv(Vd+V); r=y-m; c1=r@C@r; f=(m@C@y)/(m@C@m)   # scale 1 and free scale
                Vs=V-np.outer(m,m)*.045**2; f0=y.sum()/m.sum(); C2=np.linalg.inv(Vd+Vs*f0**2); f=(m@C2@y)/(m@C2@m); c2=(y-f*m)@C2@(y-f*m); one=np.ones(7); er=y.sum()/m.sum()*np.hypot((one@Vd@one)**.5/y.sum(),(one@V@one)**.5/m.sum()); fits.append(dict(cut=T,births=bw,arm=a,data=y.sum(),expected=m.sum(),ratio=y.sum()/m.sum(),err=er,chi2_scale1=c1,chi2_free=c2,near_excess=(y-m)[:4].sum(),xray=p['xray'].sum()))
                for i in range(7): out.append(dict(cut=T,births=bw,arm=a,lo=BF[i],hi=BF[i+1],data=y[i],data_err=Vd[i,i]**.5,exp=m[i],exp_err=V[i,i]**.5,**{k:v[i] for k,v in p.items()}))
    o=pd.DataFrame(out); o['ratio']=o.data/o.exp; o['err']=o.ratio*np.hypot(o.data_err/o.data,o.exp_err/o.exp); o['pull']=(o.data-o.exp)/np.hypot(o.data_err,o.exp_err); o.to_csv(HERE+'/separation2.csv',index=False); fi=pd.DataFrame(fits); fi.to_csv(HERE+'/sep_fits.csv',index=False); print(fi.round(2).to_string()); print(o[(o.cut==.85)&(o.births=='w1')].drop(columns=['cut','births']).round(1).to_string()); print(o[(o.cut==.70)&(o.births=='w1')&(o.arm=='A')].round(1).to_string())
