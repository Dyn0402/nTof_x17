"""fitabs.py -- can one 12B yield describe all eight bars?  Absolute plastic spectra 40-74 ms (cosmics subtracted) against the simulation; per bar: scale f (MeV_obs = f E/(1+cE)), resolution r, and N (12B per pulse).  Profile chi2 over N. -> fitabs.csv, fitabs_prof.npz"""
from cells import *
from scipy.optimize import minimize
KP=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]]); D=pd.read_parquet('cache40.parquet'); C=pd.read_parquet('cos.parquet'); SAa=S.A.to_numpy()
rng=np.random.default_rng(9); Z=rng.normal(size=(6,len(S)))
def prep(ai,b,nb=26,hi=2.6):
    o=[]
    for d,fac in((D,1.),(C,fo)):
        q=d[d.arm==ai]; p=q[['p1','p2']].to_numpy(); g=q[['s0','s1','s2','s3']].to_numpy(); k=((g/TW[ai])[:,:4]>=1).any(1)&(p[:,b]/KP[ai,b]>p[:,1-b]/KP[ai,1-b]); o.append(p[k,b])
    e=np.geomspace(1.06*TP[ai,b],TP[ai,b]*3.6 if ai!=0 else TP[ai,b]*3.2,nb+1); h=np.histogram(o[0],e)[0].astype(float); c=np.histogram(o[1],e)[0].astype(float); m=(SAa==ai)&(GS/EW[ai]>=1).any(1)&(PS[:,b]>PS[:,1-b]); return e,h-c*fo,h+c*fo**2+(.03*c*fo)**2,PS[m,b],Z[:,m]
def model(p,e,E,z,k0): f,c,r=p; x=(E/(1+c*E)*(1+0*z)+z*abs(r)*np.sqrt(E*3.4)/(1+c*E))*f*k0; return np.histogram(x,e)[0]/len(z)/NS*Q*TF    # triggers for one 12B per pulse
def run(ai,b,pri=True):
    e,y,v,E,z=prep(ai,b); k0=KP[ai,b]
    def chi(p,N=None):
        if not(.3<p[0]<3 and -.02<=p[1]<.15 and 0<=p[2]<.4): return 1e9
        s=model(p,e,E,z,k0); vm=v+ (N or 1150)**2*s*Q*TF/NS+(.015*y)**2; n=N if N else (y*s/vm).sum()/(s*s/vm).sum(); chi.n=n; return ((y-n*s)**2/vm).sum()+(((p[2]-.15)/.06)**2 if pri else 0)
    def best(N=None): return min((minimize(chi,[f,c,.15],args=(N,),method='Nelder-Mead',options=dict(xatol=2e-3,fatol=.05,maxiter=300,initial_simplex=[[f,c,.15],[f*1.15,c,.15],[f,c+.03,.15],[f,c,.2]])) for f,c in((1.,0.),(1.25,.04))),key=lambda o:o.fun)
    o=best(); chi(o.x); n=chi.n; Ns=np.arange(750,1801,75); pr=[]
    for N in Ns: q=best(N); pr.append((q.fun,q.x[0]/(1+q.x[1]*3)*k0,*q.x))
    return n,o,np.array(pr),Ns,(e,y,v,model(o.x,e,E,z,k0)*n)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor as PP
    J=[(a,b) for a in range(4) for b in(0,1)]
    with PP(2) as p: R=list(p.map(run,*zip(*J)))
    rows=[];o={}
    for (a,b),(n,m,pr,Ns,sp) in zip(J,R):
        ok=Ns[pr[:,0]<pr[:,0].min()+1*max(1,m.fun/22)]; rows.append(dict(bar=f'{ARM[a]}{b+1}',N=n,N_lo=ok.min(),N_hi=ok.max(),chi2=m.fun,f=m.x[0],c=m.x[1],r=m.x[2],mV_per_MeV_at3=m.x[0]/(1+3*m.x[1])*KP[a,b])); o[f'{ARM[a]}{b+1}']=pr
    T=pd.DataFrame(rows); T.to_csv('fitabs.csv',index=False); print(T.round(3).to_string()); tot=sum(r[2][:,0] for r in R); print('N',Ns); [print(r['bar'],pr[:,0].round(0).astype(int).tolist()) for r,(_,_,pr,_,_) in zip(rows,R)]; print('sum',tot.round(0)); i=tot.argmin(); print('common N',Ns[i],'scales mV/MeV at 3 MeV',{r['bar']:round(x[2][i,1],1) for r,x in zip(rows,R)}); np.savez('fitabs_prof.npz',Ns=Ns,**o)
