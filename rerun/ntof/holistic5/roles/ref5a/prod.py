"""prod.py -- production run 224570 (3He): raw counts per ms in 1-2.5 MeV, 3-7, 7-15 MeV to 79 ms, and Geant4 (3He + edge) in the same bins, 50-79 included."""
import io,contextlib,os
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
m=mnew(); z=np.load(H3+'ref3/room2/r_224570.npz'); TE,AE=z['TE'],z['AE']; TT=[5,7.08,8.9,11.2,14.1,20,25.1,30.2,39.8,50.1,57.5,68,79.4]; ix=[np.argmin(abs(TE-t)) for t in TT]; TT=TE[ix]; dT=np.diff(TT)
WW=dict(soft=(1,1.75),step=(1.75,2.5),hard=(3,7),top=(7,14)); out={}
def g(x,lo,hi):
    dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; O=np.zeros((2,2,len(TT)-1)); rng=np.random.default_rng(1)
    for b in BARS:
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(8):
            s=smear(e,rng.normal(size=len(e)),*RP.ab(b)); k=(s>=lo)&(s<hi)
            for c in(0,1): u=k&((dl[q]>1)==c); O[0,c]+=np.histogram(x['ms'][q][u],TT,weights=w[u])[0]/8; O[1,c]+=np.histogram(x['ms'][q][u],TT,weights=w[u]**2)[0]/8
    return O
R=[]
for n,(lo,hi) in WW.items():
    d=np.zeros(len(TT)-1); v=d.copy()
    for b in BARS:
        c=np.r_[0,np.cumsum(z['H_'+b].sum(1)*0)]; y=np.array([np.diff(np.interp(m(np.array([lo,hi],float),b,'prod'),AE,np.r_[0,np.cumsum(z['H_'+b][i:j].sum(0))]))[0] for i,j in zip(ix[:-1],ix[1:])]); Q=float(z['Q_'+b[0]]); d+=y/Q; v+=y/Q**2
    G=g(X['3He'],lo,hi); E=g(X['E_3He'],lo,hi); R.append(pd.DataFrame(dict(win=n,t0=TT[:-1],t1=TT[1:],data=d,e=v**.5,direct=G[0,0],wand=G[0,1],eG=G[1].sum(0)**.5,edge=E[0].sum(0),eE=E[1].sum(0)**.5)))
R=pd.concat(R); R.to_csv('prod.csv',index=False); print(R.round(2).to_string())
