"""peak2.py -- C1 without a model: (a) any density that does not rise from 0.15-0.35 to 0.35-0.55 gives N2 <= N1 (binomial), with injection efficiency at low charge; (b) windows shifted (look-elsewhere of the choice);
(c) best threshold of the 'exp x threshold' null; (d) muon against no-muon points; (e) delta-ray clump template (densest 5 samples of single muons, select) + exp + flat against + Gaussian; (f) width expected"""
from refcommon import *; from scipy.stats import binom,chi2,fisher_exact,poisson
d=pool(); d=d[d.good]; ps=[]
i=pd.read_parquet(W+'select/inj_scored.parquet'); i=i[i.r>12]; print('efficiency r>12 by E',i.groupby(pd.cut(i.E,[0,.15,.25,.35,.45,.55,.7]),observed=True).hit.agg(['mean','size']).round(3).values.tolist())
print('row       N(.15-.35) N(.35-.55) p(not rising) | N(.45+-.1) vs side(.55-.75) p')
for c,l in((d.mu,'mu'),(d.r_mu.isna(),'none')):
    for s in SM+['low','all']:
        m=d[c&(d.S.isin(SM) if s=='all' else d.S.str.startswith(s) if s=='low' else d.S==s)].mb; a,b,u=[((m>x)&(m<=y)).sum() for x,y in((.15,.35),(.35,.55),(.55,.75))]
        p=binom.sf(b-1,a+b,.5); q=binom.sf(b-1,b+a,.6); print(f'{l:5s}{s:5s} {a:4d} {b:4d} p={p:.2g} Z={norm.isf(p):.1f}  if eff of low bin only 2/3: p={q:.2g} | above {u}: max of both sides excess {b-max(a,u)} +- {(b+max(a,u))**.5:.1f}')
        if l=='mu' and s in('A2','lowA','lowB'): ps.append(p)
X=-2*np.log(ps).sum(); print('independent of Run 1 (A2, lowA, lowB) Fisher p',chi2.sf(X,6),'Z',norm.isf(chi2.sf(X,6)))
for s in('A2','low','all'):
    m=d[d.mu&(d.S.isin(SM) if s=='all' else d.S.str.startswith(s))].mb; r=f0(H(m),'exp x threshold'); print(s,'exp x threshold null: slope %.2f, threshold at m = %.2f, width %.3f'%(r.x[0],r.x[1],max(abs(r.x[2]),.01)))
f=lambda q:((q.mb>.35)&(q.mb<.55)).sum(); A=d[d.mu&d.mb.between(.15,2.15)]; B=d[d.r_mu.isna()&d.mb.between(.15,2.15)]; print('share in .35-.55: muon',f(A),len(A),'no muon',f(B),len(B),'Fisher exact p',fisher_exact([[f(A),len(A)-f(A)],[f(B),len(B)-f(B)]])[1])
# clump template
P=[]
for r in('A1','A2'):
    M=pd.read_parquet(W+f'select/pairs_{r}.parquet',columns=['is_mu','nreg','prof_x','E']); M=M[M.is_mu&(M.nreg==1)]; pr=np.clip(np.stack(M.prof_x),0,None); P.append(np.lib.stride_tricks.sliding_window_view(pr[:,4:22],5,axis=1).sum(2).max(1)/pr.sum(1)*M.E.to_numpy())
P=np.concatenate(P); print('clump quantiles 16 50 84',np.quantile(P,[.16,.5,.84]).round(3)); T=np.histogram(P,ed)[0]; T=T/T.sum()
def em(h,C,n=400):
    a=np.full(len(C),h.sum()/len(C))
    for _ in range(n): a=a*(C@(h/np.maximum(a@C,1e-12)))
    y=np.maximum(a@C,1e-9); return 2*(y-h+np.where(h>0,h*np.log(np.maximum(h,1e-9)/y),0)).sum(),a
cm=(ed[1:]+ed[:-1])/2; base=[T,np.ones(nb)/nb]+[np.exp(-cm/t)/np.exp(-cm/t).sum() for t in(.2,.4,.8)]; gg=[nor(G(fine,m,.045)) for m in np.arange(.36,.6,.03)]; rng=np.random.default_rng(3)
Q={}
for r in('A1','A2','B'): q=pd.read_parquet(W+f'select/cand_{r}.parquet'); Q['select '+r]=q.E[q.mu&(q.r>12)]
for s in('A1','A2','low'): Q['fit '+s]=d[d.mu&d.S.str.startswith(s)].mb
for k,m in Q.items():
    h=H(m).astype(float); r0=em(h,np.array(base)); t=r0[0]-min(em(h,np.array(base+[g]))[0] for g in gg); y=r0[1]@np.array(base); q=[]
    for _ in range(150): z=rng.poisson(y).astype(float); q.append(em(z,np.array(base),150)[0]-min(em(z,np.array(base+[g]),150)[0] for g in gg))
    q=np.array(q); print(k,'n',int(h.sum()),'clump+exp+flat dev %.1f /%d; + Gaussian dT %.1f, toys 95 %% %.1f max %.1f p %.3f; clump share %.2f'%(r0[0],nb,t,np.quantile(q,.95),q.max(),(np.sum(q>=t)+1)/151,r0[1][0]/h.sum()))
print('expected sigma/m: W=26 eV, F=.2, f=.55:',round((.026*.75/2.96)**.5,3),' + gain cells/files 5 % + 3 %:',round((.026*.75/2.96+.05**2+.03**2)**.5,3),'-> sigma(m=.455)',round(.455*(.026*.75/2.96+.05**2+.03**2)**.5,3))
