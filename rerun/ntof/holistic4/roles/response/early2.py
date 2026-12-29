"""early2.py -- early singles 1-20 ms per 7e12 p, data / Geant4 for the three targets: old curve (scint_cal, compression at fixed mV, gains_c) against the tube law of resp.py per period. Geant4, 12B removal and capture weights are those of hard/lib.py. -> early2.csv, early2_bars.csv, missing2.csv"""
import os,sys; H=os.getcwd()+'/'; import resp as RP; sys.path.insert(0,H+'../hard'); os.chdir('../hard'); import lib as HL; from lib import *; X={s:loadmc(s) for s in('none','B4C','3He','E_none','E_3He','E_nopb')}; os.chdir(H)
PR=dict(none='none',B4C='pre',**{'3He':'pre','prod':'prod'}); T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95]); WIN=dict(hard=(3,7),h34=(3,4),h45=(4,5),h57=(5,7),h79=(7,9),soft=(1,1.75),step=(1.8,2.4))
def mold(E,b,per): g=GN[per,b]; return mv(E,g*P.k[b],P.c[b]*g)
def mnew(dk=1.,ds=1.,gam=False): return lambda E,b,per: RP.mV(E,b,PR[per],dk=dk*(RP.G.k_gamma[b]/RP.G.k_prod[b] if gam else 1.),ds=ds)
def data(per,E,m):
    out=np.zeros((8,len(T)-1,2)); ZP=np.load(H3+'ref3/room2/r_224570.npz'); u,v=np.searchsorted(ZP['TE'],[L0,L1]); Q=np.zeros(8); N=np.zeros((8,len(T)-1))
    for r in RUN[per]:
        z=np.load(H3+f'ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']
        for i,b in enumerate(BARS):
            C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.diff(np.array([np.interp(np.log(T),np.log(TE),C[:,k]) for k in range(400)]).T,axis=0); e=m(np.array(E,float),b,per); N[i]+=[np.diff(np.interp(e,AE,np.r_[0,np.cumsum(k)]))[0] for k in h]; Q[i]+=float(z['Q_'+b[0]])
    D=N/Q[:,None]; V=(N+.5)/Q[:,None]**2
    for i,b in enumerate(BARS): l=np.diff(np.interp(m(np.array(E,float),b,'prod'),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v].sum(0))]))[0]/float(ZP['Q_'+b[0]]); D[i]-=F[per]*np.array([ex(a,c) for a,c in zip(T[:-1],T[1:])])*l/ex(ZP['TE'][u],ZP['TE'][v])
    return D,V
def sim(x,ab,nrep=4):
    r=np.random.default_rng(1); O={k:np.zeros((2,8,len(T)-1)) for k in WIN}
    for i,b in enumerate(BARS):
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>T[0])&(x['ms']<T[-1])); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(nrep):
            s=smear(e,r.normal(size=len(e)),*ab(b))
            for k,(lo,hi) in WIN.items(): m=(s>=lo)&(s<hi); O[k][0,i]+=np.histogram(x['ms'][q][m],T,weights=w[m])[0]/nrep; O[k][1,i]+=np.histogram(x['ms'][q][m],T,weights=w[m]**2)[0]/nrep
    return O
MS={n:{s:sim(x,ab) for s,x in X.items()} for n,ab in(('old',lambda b:(P.a[b],P.b[b])),('new',RP.ab))}
V=[('old',mold,'old'),('new',mnew(),'new'),('new, old width',mnew(),'old'),('new, gammas only',mnew(gam=True),'new'),('new k +2 %',mnew(1.02),'new'),('new k -2 %',mnew(.98),'new'),('new s +2 %',mnew(ds=1.02),'new'),('new s -2 %',mnew(ds=.98),'new')]; R=[];B=[];M=[]
for nm,m,w in V:
    for per in('none','B4C','3He'):
        for k,E in WIN.items():
            d,v=data(per,E,m); g,vg=MS[w][per][k]; e,ve=MS[w]['E_3He' if per=='3He' else 'E_none'][k]; n,vn=MS[w]['E_nopb'][k]; D=d.sum(); a=(g+e).sum(); c=(g+n).sum(); R.append(dict(v=nm,per=per,win=k,data=D,g4=g.sum(),edge=e.sum(),ratio_lead=D/a,ratio_nolead=D/c,stat=D/a*np.sqrt(v.sum()/D**2+(vg+ve).sum()/a**2),miss_lead=D-a,miss_nolead=D-c))
            if nm in('old','new'):
                for i,b in enumerate(BARS): s=(g+e)[i].sum(); B.append(dict(v=nm,per=per,win=k,bar=b,r=d[i].sum()/s,e=d[i].sum()/s*np.sqrt(v[i].sum()/d[i].sum()**2+(vg+ve)[i].sum()/s**2)))
                if k=='hard': M+=[dict(v=nm,per=per,t0=T[j],t1=T[j+1],data=d[:,j].sum(),g4=g[:,j].sum(),edge=e[:,j].sum(),missing=(d-g-e)[:,j].sum(),ratio=d[:,j].sum()/(g+e)[:,j].sum()) for j in range(len(T)-1)]
R=pd.DataFrame(R); B=pd.DataFrame(B); M=pd.DataFrame(M); R.to_csv('early2.csv',index=False); B.to_csv('early2_bars.csv',index=False); M.to_csv('missing2.csv',index=False); pd.set_option('display.width',240)
if __name__=='__main__':
    for c in('ratio_lead','ratio_nolead','miss_lead','miss_nolead'): print(c); print(R[R.win.isin(['hard','soft','step','h79'])].pivot(index='v',columns=['win','per'],values=c).round(2 if 'ratio' in c else 0).loc[[x[0] for x in V]].to_string())
    print(R[R.v.isin(['old','new'])].pivot(index=['v','per'],columns='win',values='ratio_lead').round(2)); print(R[R.v=='new'].pivot(index='per',columns='win',values='stat').round(3))
    for k in('hard','h57','soft'):
        for (v,p),g in B[B.win==k].groupby(['v','per']): w=1/(g.e**2+(.03*g.r)**2); mu=(w*g.r).sum()/w.sum(); print(k,v,p,g.r.round(2).tolist(),'mean %.2f chi2 %.1f/7'%(mu,(w*(g.r-mu)**2).sum()))
    print(M.pivot(index='t0',columns=['v','per'],values='ratio').round(2).to_string())
