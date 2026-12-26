"""toys2.py N T0 -- closure of the final procedure (lp.py): pseudo-data with known tau 27, 29.142, 31 ms, tail drawn from either shape with n = 4+-0.3, 8Li constant drawn within its error, cosmics within statistics; fitted as the data -> toys_final.csv"""
import sys; from lp import *
N=int(sys.argv[1]); T0=float(sys.argv[2]); rng=np.random.default_rng(11); g=get(L,t0=T0); s=slow(L,g); T=g['T']; dt=np.diff(T)*1e-3*g['nb']; b=L_(T0,n=4.); N0=(g['n']-g['cos']-smooth(g['acc'])).sum(); amp=b['p'][3]*N0/500; tot12=b['p'][0]*N0; rows=[]
for tau in(27.,29.142,31.):
    for k in range(N):
        fit.MAXW=bool(k%2); tl=tail(T,4+.3*rng.normal(),T[0]); fit.MAXW=False; sig=P(T,tau)/P(T,tau).sum()*tot12; mu=sig+tl/tl[0]*tail(T,4.,T[0])[0]*amp+g['cos']+(s[0]+s[1]*rng.normal())*dt+smooth(g['acc']); h=dict(g); h['n']=rng.poisson(mu).astype(float); h['cos']=g['cos']*(1+rng.normal()*g['ecos']); o=Lp(T0,g=h,s=s); rows.append(dict(true=tau,tau=o['tau'],err=o['err'],chi2=o['chi2']/o['ndf']))
R=pd.DataFrame(rows); R['pull']=(R.tau-R.true)/R.err; G=R.groupby('true').agg(tau=('tau','mean'),sd=('tau','std'),err=('err','median'),pull=('pull','mean'),pullsd=('pull','std'),chi2=('chi2','mean'),n=('tau','size')).reset_index(); G['bias']=G.tau-G.true; G['ebias']=G.sd/G.n**.5; G.to_csv('toys_final.csv',index=False); print(G.round(3).to_string())
