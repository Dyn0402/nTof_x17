"""fit.py <manifest.csv> -- source fit.  manifest: src,stem,ndec,flat,sel (one row per simulated file; ndec = decays generated).  Free scales >= 0: 12B decays in capsule, plastic, wall, liquid+vessel (ratio of geant/field/production.csv), chamber parts.  Capsule tail beyond 60 mm: measured (tail2, wrongfrac), nuisance with prior.
Fit on even run blocks, chi2 on odd ones.  15 % systematic error on every simulated crossing class and far class, 3 % on own triggers. -> fit.csv, fitpred.csv, cache/simobs.pkl"""
import sys,os,pickle,numpy as np,pandas as pd; from scipy.optimize import least_squares; from simobs import run
MF=sys.argv[1]; TAG=sys.argv[2] if len(sys.argv)>2 else ''; M=pd.read_csv(MF); lib=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/b12_out_geant2.csv'); lib['c']=lib.volume.str.split(':').str[0]; NY={c:np.exp(-.005*q.y_mm).mean() for c,q in lib.groupby('c')}
P=f'cache/simobs{TAG}.pkl'
if not os.path.exists(P): pickle.dump([run(r.stem,r.ndec,bool(r.flat)) | {'src':r.src,'flat':r.flat} for r in M.itertuples()],open(P,'wb'))
Z=pickle.load(open(P,'rb')); S={}; V={}; ND={}
for o in Z:
    s=o['src']; ND[s]=ND.get(s,0)+o['ndec']*(NY[s] if o['flat'] and s in NY else 1.)
    for k,v in o.items():
        if isinstance(v,tuple): S.setdefault(s,{}); S[s][k]=S[s].get(k,0)+v[0]; V.setdefault(s,{}); V[s][k]=V[s].get(k,0)+v[1]
src=[s for s in('caps','plastic','wall','liquid','lsvessel','chamber') if s in S]; r={s:{k:S[s][k]/ND[s] for k in S[s]} for s in src}; er={s:{k:V[s][k]**.5/ND[s] for k in S[s]} for s in src}; g=lambda s,k:r[s].get(k,0.); ge=lambda s,k:er[s].get(k,0.)
if 'lsvessel' in src and 'liquid' in src and os.environ.get('KEEP') is None:
    pr=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/production.csv').set_index('cls').per_neutron; f=7.50/19.6
    for k in set(r['liquid'])|set(r['lsvessel']): r['liquid'][k]=g('liquid',k)+f*g('lsvessel',k); er['liquid'][k]=np.hypot(ge('liquid',k),f*ge('lsvessel',k))
    src.remove('lsvessel')
D=pd.read_csv('fitdata.csv').set_index(['half','obs']); X=[c+'_'+p for c in('both','exit','entry') for p in('AC','CA','BD','DB')]; T0={'A':(.013,.006),'C':(.0145,.0045),'D':(.016,.004)}; NT=np.array([.003,.0015]*3)
obs=['own_'+a for a in 'ABCD']+X+[f'{f}S_{d}_{a}' for a in 'ACD' for f in('f60','f100') for d in('in','out')]
def dat(h):
    v,e=[],[]
    for o in obs:
        if o.startswith('f') and '_out_' in o: b=o.replace('_out_','_'); i=o.replace('_out_','_in_'); x=D.val[h,b]-D.val[h,i]; y=np.hypot(D.err[h,b],D.err[h,i])
        else: x,y=D.val[h,o],D.err[h,o]
        v.append(x); e.append(y)
    return np.array(v),np.array(e)
def pred(p,tl,ss=None):
    N=dict(zip(src if ss is None else ss,np.abs(p))); y,e=[],[]
    for o in obs:
        if o[0]!='f': y.append(sum(N[s]*g(s,o) for s in N)); e.append(np.hypot(sum((N[s]*ge(s,o))**2 for s in N)**.5,(.03 if o.startswith('own') else .15)*y[-1]))
        else:
            a=o[-1]; tk=sum(N[s]*(g(s,'trk_in_'+a)+g(s,'trk_out_'+a)) for s in N); x=sum(N[s]*g(s,o) for s in N if s!='caps')/tk; ex=np.hypot(sum((N[s]*ge(s,o))**2 for s in N if s!='caps')**.5/tk,.15*x)
            if '_out_' in o: x+=tl[2*'ACD'.index(a)+(o.startswith('f100'))]*N['caps']*(g('caps','trk_out_'+a))/tk
            y.append(x); e.append(ex)
    return np.array(y),np.array(e)
def fit(h,ss=src):
    v,e=dat(h); T=np.array([x for a in 'ACD' for x in T0[a]]); sc=np.array([4e6]+[4e5]*(len(ss)-1)); n=len(ss); prev=None
    def res(q,es): y,_=pred(q[:n]*sc,q[n:],ss); return np.r_[(v-y)/np.hypot(e,es),(q[n:]-T)/NT]
    best=None
    for st in(.3,1.,3.):
        q=np.r_[1.,np.full(n-1,st),T]
        for _ in range(4): _,es=pred(q[:n]*sc,q[n:],ss); R=least_squares(res,q,args=(es,),x_scale=np.r_[np.ones(n),NT],bounds=(np.r_[np.zeros(n),np.zeros(6)],np.inf)); q=R.x
        if best is None or 2*R.cost<best[0]: best=(2*R.cost,q,R.jac,es)
    c,q,J,es=best; cv=np.linalg.pinv(J.T@J); return c,q[:n]*sc,cv[:n,:n]*np.outer(sc,sc),q[n:],es
if __name__=='__main__':
    print('sources',src,{s:f'{ND[s]:.3g}' for s in ND}); print(pd.DataFrame({s:{o:g(s,o) for o in obs+['trk_in_A','trk_out_A','trkS_in_A']} for s in src}).to_string(float_format='%.2e'))
    c,p,cv,tl,es=fit('even'); vo,eo=dat('odd'); own=lambda h:sum(D.val[h,'own_'+a] for a in 'ABCD'); f=own('odd')/own('even'); y,_=pred(p,tl); yo=np.array([a*(1 if o[0]=='f' else f) for a,o in zip(y,obs)]); xo=(((vo-yo)/np.hypot(eo,es*np.array([1 if o[0]=='f' else f for o in obs])))**2).sum(); ndf=len(obs)-len(src)
    print('chi2 even %.1f / %d, odd (no refit) %.1f / %d'%(c,ndf,xo,len(obs))); O=[]
    tot={a:sum(p[i]*g(s,'own_'+a) for i,s in enumerate(src)) for a in 'ABCD'}
    for i,s in enumerate(src): O.append(dict(src=s,decays=p[i],e=cv[i,i]**.5,per100caps=100*p[i]/p[0],**{'own_'+a:p[i]*g(s,'own_'+a)/tot[a] for a in 'ABCD'},**{'trk_'+a:p[i]*(g(s,'trk_in_'+a)+g(s,'trk_out_'+a))/sum(p[j]*(g(t,'trk_in_'+a)+g(t,'trk_out_'+a)) for j,t in enumerate(src)) for a in 'ACD'}))
    O=pd.DataFrame(O); print(O.round(4).to_string()); print('tails',tl.round(4)); O.to_csv(f'fit{TAG}.csv',index=False)
    v,e=dat('even'); q=pd.DataFrame(dict(obs=obs,even=v,e=e,fit=y,e_sim=es,pull=(v-y)/np.hypot(e,es),odd=vo,fit_odd=yo)); q.to_csv(f'fitpred{TAG}.csv',index=False); print(q.round(4).to_string())
    for drop in src[1:]: ss=[s for s in src if s!=drop]; c2=fit('even',ss)[0]; print('without',drop,'chi2 %.1f (+%.1f)'%(c2,c2-c))
