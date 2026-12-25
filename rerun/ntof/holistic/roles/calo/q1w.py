"""Wall: 12B sim against late triggers minus cosmics: scale, MIP-relative spectrum, multiplicity of wall groups (adjacent / non-adjacent), accidentals from the off window."""
from lib import *
S=pd.concat([sim(t)[0] for t in ('b12m','b12d') if glob.glob(f'sim/{t}_*.parquet')],ignore_index=True); R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); D=pd.read_parquet('late40.parquet'); c=add(data(OFF)); c=c[c.hw].copy()
B=[R.f.unstack().to_numpy(),R.c.unstack().to_numpy()]
def cal(d):  # true MeV with the 12B response
    a=d.arm.to_numpy()
    for i in(0,1): x=d[f'P{i+1}'].to_numpy(); d[f'P{i+1}']=x/np.maximum(B[0][a,i]-B[1][a,i]*x,.2)
    return add(d)
D=cal(D); c=cal(c); S=add(S); rng=np.random.default_rng(3); COS=[.0505,.054,.054,.05]
def ngr(d,th,s=1.):
    G=d[['E0','E1','E2','E3']].to_numpy()*s>=th; n=G.sum(1); far=(G[:,0]&G[:,2])|(G[:,1]&G[:,3])|(G[:,0]&G[:,3]); return n>=2,far&(n>=2)
rows=[]
for a in range(4):
    d=D[(D.arm==a)&(D.P>=3.3)&(D.Wm>=.32)]; k=c[(c.arm==a)&(c.P>=3.3)&(c.Wm>=.32)]; tot=(D.arm==a).sum(); wc=COS[a]*tot/(c.arm==a).sum()
    m=S.arm==a; G0=S.loc[m,['g0','g1','g2','g3']].to_numpy(float); T=S.loc[m,['T1','T2']].max(axis=1).to_numpy(); G0=G0[T>=3.3]; Wm=G0.max(1); z=rng.normal(size=len(Wm)); e=np.arange(.35,1.6,.05); h0=np.histogram(d.Wm,e)[0]; h=h0-wc*np.histogram(k.Wm,e)[0]; best=None
    for f in np.arange(.7,1.4,.01):
        for r in np.arange(0,.3,.02):
            q=np.histogram(f*(Wm+z*r*np.sqrt(Wm*.47)),e)[0]; N=h.sum()/q.sum(); x=(((h-N*q)**2)/(h0+N*N*q+(.02*h)**2)).sum()
            if best is None or x<best[0]: best=(x,f,r)
    x,f,r=best; Gs=np.clip(f*(G0+rng.normal(size=G0.shape)*r*np.sqrt(G0*.47)),0,None); s=pd.DataFrame(Gs,columns=['E0','E1','E2','E3']); s['Wm']=Gs.max(1); s=s[s.Wm>=.32]
    n=len(d)-wc*len(k); r_=dict(arm=ARM[a],scale=f,res=r,chi2=x,ndf=len(e)-3,hi_data=((d.Wm>.76*f).sum()-wc*(k.Wm>.76*f).sum())/n,hi_sim=(s.Wm>.76*f).mean())
    off=(d[[f'g{i}o' for i in range(4)]].to_numpy()/W[a]>=.285*f).any(1).mean()
    for th in(.15,.285,.4):
        u,v=ngr(d,th*f); uk,vk=ngr(k,th*f); us,vs=ngr(s,th*f); r_[f'n2_d{th}']=100*(u.sum()-wc*uk.sum())/n; r_[f'n2_s{th}']=100*us.mean(); r_[f'far_d{th}']=100*(v.sum()-wc*vk.sum())/n; r_[f'far_s{th}']=100*vs.mean(); r_[f'efar_s{th}']=100*vs.sum()**.5/len(s)
    r_['acc%']=100*off; r_['nsim']=len(s); r_['ndata']=int(n); rows.append(r_)
R2=pd.DataFrame(rows); print(R2.round(3).T.to_string()); R2.to_csv('b12_wall.csv',index=False)
