"""r2/fit.py -- |dtb| fit of own-arm two-track events: prompt template (beam-off pairs, or digitised 12B) + random template.  The random rate is measured in silent arms (own_rand) and compared with the free fit. -> fit_tb.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; from q1 import *; from scipy.optimize import minimize
E=np.r_[np.arange(0,601,40),700.]; BE=[8,10,12,14,16,20,25,32,42,55,76]; WN=[('8-12',[0,1]),('12-16',[2,3]),('16-25',[4,5]),('8-25',range(6)),('12-25',[2,3,4,5]),('25-42',[6,7]),('42-76',[8,9]),('25-76',[6,7,8,9])]; rng=np.random.default_rng(4)
P=pd.read_parquet('r2/own_pairs.parquet'); ON=pd.read_csv('r2/own_n.csv'); C=pairs(pd.read_parquet('r2/pairs_tb_cosmic.parquet')); R1=pd.read_parquet('r2/own_rand.parquet'); N1=pd.read_csv('r2/own_rand_n.csv'); R2=pd.read_parquet('r2/rand_tracks.parquet'); N2=pd.read_csv('r2/rand_n.csv'); S=pd.read_parquet('r2/pairs_tb_beam.parquet'); S=S[S.n==1]
P['arm']=P.arm.astype(str); P=P.assign(x_split_child=False,y_split_child=False,x_n_strips=9,y_n_strips=9,cut300=(P.x_t0<=300)&(P.y_t0<=300)); BB=P.drop_duplicates(['ev','arm']).set_index(['ev','arm']).b; pB=pairs(P); pB['b']=BB.reindex(pd.MultiIndex.from_frame(pB[['ev','arm']])).to_numpy()
def rand_t(a,late,bs):          # random tracks: density per ns (flat part 200-560) and a sample of |dt|
    if late: r=R2[(R2.arm==a)&R2.a.isin(['B','D'])]; n=N2[(N2.K==a)&N2.trg.isin(['B','D'])].n.sum()
    else: r=R1[(R1.arm==a)&R1.a.isin(['B','D'])&R1.b.isin(bs)]; n=N1[(N1.K==a)&N1.trg.isin(['B','D'])&N1.b.isin(bs)].n.sum()
    k=r.tb.between(200,480).sum(); den=k/n/280; hi=r.tb.between(480,700).sum()/n; e=k**.5/n/280; lo=den*(480+120); t=np.r_[rng.uniform(-120,480,int(3e5*lo/(lo+hi))),rng.choice(r.tb[r.tb>=480],int(3e5*hi/(lo+hi)))]; s=S[S.arm==a].tb.to_numpy(); d=np.abs(t-rng.choice(s,len(t))); return lo+hi,np.hypot(e/den,.0)*(lo+hi),np.histogram(d,E)[0]/len(d)
def fit(o,H0,H1,R=None):
    f=lambda v:(lambda m:(m-o*np.log(m)).sum())(np.maximum(v[0]*H0+(R if R is not None else v[1])*H1,1e-6)); r=minimize(f,[o.sum()*.8,o.sum()*.2],bounds=[(0,None)]*2,method='L-BFGS-B').x; return (r[0],R) if R is not None else tuple(r)
def run(tmpl,lab,sel=lambda p:p.k>0,frac=1.):
    O=[]
    for a in 'AC':
        h0=tmpl[a].astype(float)
        for w,bs in WN:
            q=pB[(pB.arm==a)&pB.b.isin(list(bs))]; q=q[sel(q)]; o=np.histogram(abs(q.dt),E)[0]; z=ON[(ON.K==a)&ON.b.isin(list(bs))&(ON.ntr>=1)]; N=z.n.sum(); more=z[z.ntr>=3].n.sum(); rr,er,H1=rand_t(a,min(bs)>=6,list(bs)); H0=h0/h0.sum()
            v=fit(o,H0,H1); fx=fit(o,H0,H1,rr*N*frac)[0]; B=np.array([fit(rng.poisson(o),(lambda x:x/x.sum())(rng.poisson(h0)),H1) for _ in range(60)]); m=v[0]*H0+v[1]*H1; O.append(dict(templ=lab,arm=a,win=w,N=N,pairs=o.sum(),prompt=100*v[0]/N,e_p=100*B[:,0].std()/N,random=100*v[1]/N,e_r=100*B[:,1].std()/N,chi2=((o-m)**2/np.maximum(m+(v[0]/h0.sum())**2*h0,1)).sum(),rand_indep=100*rr*frac,e_ri=100*er*frac,prompt_fixed=100*fx/N,e_pf=100*(o.sum()**.5)/N))
    return pd.DataFrame(O)
if __name__=='__main__':
    T={a:np.histogram(abs(C[C.arm==a].dt),E)[0] for a in 'AC'}; O=run(T,'cosmic pairs'); print(O.round(3).to_string()); O.to_csv('r2/fit_tb_cosmic.csv',index=False)
