"""short.py (final lifetimes: 28Al in the plastics at 1.3-2.5 MeV, where mg27.py finds no second activity; 16N and 8Li with 28Al and a 48 min activity in the model -> al28_final.csv, short_final.csv) from mg27.py -- second, longer activity in the wall singles: 28Al + 27Mg (816.7 s) + 16N + 8Li, per run-group constants; free lifetimes; spectra of both; even/odd runs -> mg27.csv, mg27_spec.npz"""
from slow import *
t,q,span,W=load(); tw=W['t']; run=W['run']; T27=816.7
def cov(x,T): a=np.clip(span[None,:,0],x[:,None]-T,None); b=np.minimum(span[None,:,1],x[:,None]); return np.maximum(b-a,0).sum(1)/T
s=(W['nt']<=12)&(cov(tw,3000.)>.8); tw=tw[s]; run=run[s]; u,G=np.unique(run,return_inverse=True); cnt=np.bincount(G); G=np.where(cnt[G]>=30,G,len(u)); G=np.unique(G,return_inverse=True)[1]; print('windows',s.sum(),'inside beam runs',W['on'][s].sum(),'groups',G.max()+1)
IX={}; I=lambda x:IX.setdefault(x,index(tw,t,q,x)); SW=W['SW'][s].sum(1); SP=W['SP'][s].sum(1)
YS={'walls 0.11-0.9 MeV':SW[:,EW[:-1]<.89][:,EW[1:][EW[:-1]<.89]<=1.01].sum(1),'walls 0.11-3 MeV':SW.sum(1),'walls >= 1 MeV':SW[:,EW[:-1]>=.99].sum(1),'plastic 0.6-1 MeV':SP[:,EP[:-1]<.99].sum(1),'plastic 1-4.5 MeV':SP[:,2:9].sum(1)}; rows=[]
def prof(y,fix,gr,c):
    dv=np.array([poisg(y,G,np.stack([I(x) for x in fix]+[I(z)],1))[2] for z in gr])/max(c,1); i=int(np.clip(dv.argmin(),2,len(gr)-3)); p=np.polyfit(np.log(gr[i-2:i+3]),dv[i-2:i+3],2); m=np.exp(-p[1]/2/p[0]) if p[0]>0 else np.nan; return m,m/p[0]**.5 if p[0]>0 else np.nan

def pr(y,k,fix,gr):
    GG=np.unique(G[k],return_inverse=True)[1]; Z=lambda l:np.stack([I(x)[k] for x in l],1); c=max(poisg(y[k],GG,Z(fix+[gr[len(gr)//2]]))[3],1); dv=np.array([poisg(y[k],GG,Z(fix+[z]))[2] for z in gr])/c; i=int(np.clip(dv.argmin(),2,len(gr)-3)); p=np.polyfit(np.log(gr[i-2:i+3]),dv[i-2:i+3],2); m=np.exp(-p[1]/2/p[0]); return m,m*max(p[0],1e-9)**-.5
P13=SP[:,(EP[:-1]>=1.29)&(EP[1:]<=2.51)].sum(1) if len(EP)==SP.shape[1]+1 else None; al=np.ones(len(tw),bool); rows=[]
for lab,k in(('all',al),('even',run%2==0),('odd',run%2==1)):
    for nm,fx in(('28Al alone',[T8,T16]),('with a 48 min activity',[T8,T16,4000.])): m,e=pr(P13,k,fx,np.geomspace(90,420,13)); rows.append(dict(runs=lab,model=nm,half_min=m*np.log(2)/60,err=e*np.log(2)/60))
b=poisg(P13,G,np.stack([I(z) for z in(T8,T16,T28)],1)); print('amplitude 28Al 1.3-2.5 MeV',b[0][2],b[1][2]); R=pd.DataFrame(rows); R.to_csv('al28_final.csv',index=False); print(R.round(3).to_string(),flush=True)
F=[T28,4000.]; YS['triggers']=W['nt'][s]; YS['plastic 3-8 MeV']=SP[:,7:11].sum(1); out=[]
for nm,fr,fx,gr in(('walls 0.11-3 MeV','16N',[T8],np.geomspace(2.5,45,11)),('triggers','8Li',[],np.geomspace(.35,5,11)),('plastic 3-8 MeV','8Li',[],np.geomspace(.35,5,11)),('walls 0.11-3 MeV','8Li',[T16],np.geomspace(.35,5,11))):
    f=fx+(F if 'walls' in nm else []); m,e=pr(YS[nm],al,f,gr); o=[T8,T16]+(F if 'walls' in nm else []); b=poisg(YS[nm],G,np.stack([I(z) for z in o],1)); j=1 if fr=='16N' else 0; out.append(dict(rate=nm,nuclide=fr,tau_s=m,err=e,half=m*np.log(2),ehalf=e*np.log(2),A=b[0][j],eA=b[1][j])); print(out[-1],flush=True)
pd.DataFrame(out).to_csv('short_final.csv',index=False)
