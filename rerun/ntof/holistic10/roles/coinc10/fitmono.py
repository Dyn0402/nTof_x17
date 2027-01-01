"""fitmono.py -- two single-photon sources (any energies, any places) against the missing part with 3He (partners 9 + singles 5 numbers), and one cascade + one single-photon source -> fitmono.csv"""
from fit import *
base=list(C_)
for c_ in('near','mid','shell','h1'):
    sel=cl==c_; i=np.flatnonzero(sel)
    for E in(4.1,5.1,6.1,7.1,8.1,9.1):
        n,B,S=m.mix(('1',E),sel); x,b=shares(n,B+S,NB); x,b=v9(x),v9(b); y=np.einsum('p,pjk,j->k',m.w[i],Pt[i],spec(('1',E))[0]); v=np.array([y[k].sum() for k in kk]); v/=v[4:].sum(); C_[f'photon {E:.0f}',c_]=(x,np.cov(b.T),v)
mono=[k for k in C_ if k not in base]; T=[]
for kind,L in(('two photons',itertools.combinations(mono,2)),('cascade + photon',itertools.product(base,mono))):
    for a,b in L:
        for f in(.2,.35,.5,.65,.8): e={p:chi([(a,f),(b,1-f)],p) for p in J}; T.append(dict(kind=kind,a=' '.join(a),b=' '.join(b),fa=f,par3=e['3He'][0],spe3=e['3He'][1],sum3=sum(e['3He']),all3=sum(sum(v) for v in e.values())))
T=pd.DataFrame(T); T['p']=X2.sf(T.sum3,13); T.to_csv('fitmono.csv',index=False)
for k,g in T.groupby('kind'): print(k,len(g),'p>.05:',(g.p>.05).sum()); print(g.sort_values('sum3').head(8).round(3).to_string()); print(g[g.par3<16.9].shape)
