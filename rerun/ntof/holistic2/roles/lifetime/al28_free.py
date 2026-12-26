"""mg27.py -- second, longer activity in the wall singles: 28Al + 27Mg (816.7 s) + 16N + 8Li, per run-group constants; free lifetimes; spectra of both; even/odd runs -> mg27.csv, mg27_spec.npz"""
from slow import *
t,q,span,W=load(); tw=W['t']; run=W['run']; T27=816.7
def cov(x,T): a=np.clip(span[None,:,0],x[:,None]-T,None); b=np.minimum(span[None,:,1],x[:,None]); return np.maximum(b-a,0).sum(1)/T
s=(W['nt']<=12)&(cov(tw,3000.)>.8); tw=tw[s]; run=run[s]; u,G=np.unique(run,return_inverse=True); cnt=np.bincount(G); G=np.where(cnt[G]>=30,G,len(u)); G=np.unique(G,return_inverse=True)[1]; print('windows',s.sum(),'inside beam runs',W['on'][s].sum(),'groups',G.max()+1)
IX={}; I=lambda x:IX.setdefault(x,index(tw,t,q,x)); SW=W['SW'][s].sum(1); SP=W['SP'][s].sum(1)
YS={'walls 0.11-0.9 MeV':SW[:,EW[:-1]<.89][:,EW[1:][EW[:-1]<.89]<=1.01].sum(1),'walls 0.11-3 MeV':SW.sum(1),'walls >= 1 MeV':SW[:,EW[:-1]>=.99].sum(1),'plastic 0.6-1 MeV':SP[:,EP[:-1]<.99].sum(1),'plastic 1-4.5 MeV':SP[:,2:9].sum(1)}; rows=[]
def prof(y,fix,gr,c):
    dv=np.array([poisg(y,G,np.stack([I(x) for x in fix]+[I(z)],1))[2] for z in gr])/max(c,1); i=int(np.clip(dv.argmin(),2,len(gr)-3)); p=np.polyfit(np.log(gr[i-2:i+3]),dv[i-2:i+3],2); m=np.exp(-p[1]/2/p[0]) if p[0]>0 else np.nan; return m,m/p[0]**.5 if p[0]>0 else np.nan
rows=[]; g28=np.geomspace(70,420,13); g2=np.geomspace(600,20000,8)
for nm in('walls 0.11-3 MeV','walls >= 1 MeV','plastic 0.6-1 MeV','plastic 1-4.5 MeV'):
  for par in(None,0,1):
    y=YS[nm]; k=np.ones(len(y),bool) if par is None else run%2==par; yy=y[k]; GG=np.unique(G[k],return_inverse=True)[1]; D=np.array([[poisg(yy,GG,np.stack([I(T8)[k],I(T16)[k],I(a)[k],I(b)[k]],1))[2] for b in g2] for a in g28]); c=max(poisg(yy,GG,np.stack([I(T8)[k],I(T16)[k],I(T28)[k],I(4000.)[k]],1))[3],1); D/=c; m=D.min(1); i=int(np.clip(m.argmin(),2,len(g28)-3)); p=np.polyfit(np.log(g28[i-2:i+3]),m[i-2:i+3],2); tb=np.exp(-p[1]/2/p[0]); j=D.min(0); ok=g2[j<j.min()+1]; b=poisg(yy,GG,np.stack([I(T8)[k],I(T16)[k],I(T28)[k],I(4000.)[k]],1))
    rows.append(dict(rate=nm,runs={None:'all',0:'even',1:'odd'}[par],T28_min=tb*np.log(2)/60,err=tb*p[0]**-.5*np.log(2)/60 if p[0]>0 else np.nan,T2_min_lo=ok.min()*np.log(2)/60,T2_min_hi=ok.max()*np.log(2)/60,A28=b[0][2],e28=b[1][2],no_second=m.min()-0)); print(rows[-1],flush=True)
R=pd.DataFrame(rows).drop(columns='no_second'); R.to_csv('al28_final.csv',index=False)

# the ~10 s and ~1 s components with 28Al and the long activity in the model
F=[T28,4000.]; out=[]
YS['triggers']=W['nt'][s]; YS['plastic 3-8 MeV']=SP[:,7:11].sum(1)
for nm,fr,fx,gr in(('walls 0.11-3 MeV','16N',[T8],np.geomspace(2.5,45,13)),('plastic 1-4.5 MeV','16N',[T8],np.geomspace(2.5,45,13)),('walls 0.11-3 MeV','8Li',[T16],np.geomspace(.35,5,11)),('triggers','8Li',[T16],np.geomspace(.35,5,11)),('plastic 3-8 MeV','8Li',[T16],np.geomspace(.35,5,11))):
    y=YS[nm]; m,e=prof(y,fx+F,gr,max(poisg(y,G,np.stack([I(z) for z in [T8,T16]+F],1))[3],1)); b=poisg(y,G,np.stack([I(z) for z in [T8,T16]+F],1)); j=1 if fr=='16N' else 0; out.append(dict(rate=nm,nuclide=fr,tau_s=m,err=e,half=m*np.log(2),ehalf=e*np.log(2),A=b[0][j],eA=b[1][j]))
O=pd.DataFrame(out); O.to_csv('short_final.csv',index=False); print(O.round(3).to_string())
