"""mg27.py -- second, longer activity in the wall singles: 28Al + 27Mg (816.7 s) + 16N + 8Li, per run-group constants; free lifetimes; spectra of both; even/odd runs -> mg27.csv, mg27_spec.npz"""
from slow import *
t,q,span,W=load(); tw=W['t']; run=W['run']; T27=816.7
def cov(x,T): a=np.clip(span[None,:,0],x[:,None]-T,None); b=np.minimum(span[None,:,1],x[:,None]); return np.maximum(b-a,0).sum(1)/T
s=(W['nt']<=12)&(cov(tw,3000.)>.8); tw=tw[s]; run=run[s]; u,G=np.unique(run,return_inverse=True); cnt=np.bincount(G); G=np.where(cnt[G]>=30,G,len(u)); G=np.unique(G,return_inverse=True)[1]; print('windows',s.sum(),'inside beam runs',W['on'][s].sum(),'groups',G.max()+1)
IX={}; I=lambda x:IX.setdefault(x,index(tw,t,q,x)); SW=W['SW'][s].sum(1); SP=W['SP'][s].sum(1)
YS={'walls 0.11-0.9 MeV':SW[:,EW[:-1]<.89][:,EW[1:][EW[:-1]<.89]<=1.01].sum(1),'walls 0.11-3 MeV':SW.sum(1),'walls >= 1 MeV':SW[:,EW[:-1]>=.99].sum(1),'plastic 0.6-1 MeV':SP[:,EP[:-1]<.99].sum(1),'plastic 1-4.5 MeV':SP[:,2:9].sum(1)}; rows=[]
def prof(y,fix,gr,c):
    dv=np.array([poisg(y,G,np.stack([I(x) for x in fix]+[I(z)],1))[2] for z in gr])/max(c,1); i=int(np.clip(dv.argmin(),2,len(gr)-3)); p=np.polyfit(np.log(gr[i-2:i+3]),dv[i-2:i+3],2); m=np.exp(-p[1]/2/p[0]) if p[0]>0 else np.nan; return m,m/p[0]**.5 if p[0]>0 else np.nan
for nm,y in YS.items():
    r=dict(rate=nm); X1=[T8,T16,T28]; b1=poisg(y,G,np.stack([I(x) for x in X1],1)); X2=X1+[T27]; b2=poisg(y,G,np.stack([I(x) for x in X2],1)); c=b2[3]; r.update(A28_only=b1[0][2],A28=b2[0][2],e28=b2[1][2],A27=b2[0][3],e27=b2[1][3],A16=b2[0][1],e16=b2[1][1],A8=b2[0][0],e8=b2[1][0],gain_dev=(b1[2]-b2[2])/max(c,1),chi2=c)
    m,e=prof(y,[T8,T16],np.geomspace(90,600,14),c); r.update(T28_alone_min=m*np.log(2)/60,e_alone=e*np.log(2)/60); m,e=prof(y,[T8,T16,T27],np.geomspace(90,420,13),c); r.update(T28_with27_min=m*np.log(2)/60,e_with=e*np.log(2)/60); m,e=prof(y,[T8,T16,T28],np.geomspace(300,6000,13),c); r.update(T27_free_min=m*np.log(2)/60,e27_free=e*np.log(2)/60); rows.append(r)
R=pd.DataFrame(rows); R.to_csv('mg27.csv',index=False); print(R.round(3).T.to_string()); sp={}
X=np.stack([I(x) for x in(T8,T16,T28,T27)],1)
for nm,Y,E in(('W',SW,EW),('P',SP,EP)):
    sp[nm]=np.array([np.stack(poisg(Y[:,j],G,X)[:2]) for j in range(Y.shape[1])]); w=np.diff(E)[:Y.shape[1]]; print(nm,'bin | 28Al | 27Mg [Hz per pulse]'); [print(f'  {E[j]:.2f}-{E[j+1]:.2f}  {sp[nm][j,0,2]:7.3f}+-{sp[nm][j,1,2]:.3f}  {sp[nm][j,0,3]:7.3f}+-{sp[nm][j,1,3]:.3f}') for j in range(Y.shape[1])]
np.savez('mg27_spec.npz',W=sp['W'],P=sp['P'],EW=EW,EP=EP)
