"""fit.py -- missing part against one and two sources (element x place), partners (9 numbers) + single spectrum (5), fractions of the hard pulses free; activity limits applied afterwards -> fit1.csv, fit2.csv"""
from spec1 import *; import itertools
J=json.load(open('cmp.json')); Q=np.r_[0:4,5]; C_={}; ELS=(7,11,13,14,16,17,19,20,22,24,25,26,28,29)
for c_ in('near','mid','shell','h1'):
    sel=cl==c_
    for z in ELS:
        n,B,S=m.mix(z,sel); x,b=shares(n,B+S,NB); x,b=v9(x),v9(b); i=np.flatnonzero(sel); c1=spec(z)[0]; y=np.einsum('p,pjk,j->k',m.w[i],Pt[i],c1); v=np.array([y[k].sum() for k in kk]); v/=v[4:].sum(); C_[lev.SY[z],c_]=(x,np.cov(b.T),v)
def chi(parts,p):
    x=sum(f*C_[k][0] for k,f in parts); cb=sum(f*f*C_[k][1] for k,f in parts); v=sum(f*C_[k][2] for k,f in parts); d=np.array(J[p]['sm'])-x; a=d@np.linalg.solve(np.array(J[p]['C'])+cb+SYS**2*np.outer(x,x),d); A,s=Y[p]; return a,(((A-v)[Q])**2/(s[Q]**2+(.1*v[Q])**2)).sum()
from scipy.stats import chi2 as X2
if __name__=='__main__':

    O=[]
    for k in C_:
        o=dict(el=k[0],place=k[1])
        for p in J: a,b=chi([(k,1.)],p); o[p+' partners']=a; o[p+' spectrum']=b; o[p+' p']=X2.sf(a,9); o[p+' ps']=X2.sf(b,5)
        O.append(o)
    O=pd.DataFrame(O); O.to_csv('fit1.csv',index=False); print(O.sort_values('3He partners').head(16).round(4).to_string())
    T=[]
    for a,b in itertools.combinations(C_,2):
        if a[0]==b[0]: continue
        for f in(.2,.35,.5,.65,.8): e={p:chi([(a,f),(b,1-f)],p) for p in J}; T.append(dict(a=' '.join(a),b=' '.join(b),fa=f,sum3=sum(e['3He']),par3=e['3He'][0],spe3=e['3He'][1],all3=sum(sum(v) for v in e.values())))
    T=pd.DataFrame(T); T['p']=X2.sf(T.sum3,13); T.to_csv('fit2.csv',index=False); print('pairs',len(T),'allowed p>.05',(T.p>.05).sum()); g=T[T.p>.05]; print(T.sort_values('sum3').head(25).round(2).to_string()); u=pd.concat([g[['a','fa']].rename(columns={'a':'s','fa':'f'}),g[['b','fa']].assign(f=1-g.fa).rename(columns={'b':'s'})[['s','f']]]); print(u.groupby(u.s.str.split().str[0]).f.agg(['size','max']).T.to_string()); print(u.groupby(u.s.str.split().str[1]).f.agg(['size','max']).T.to_string())
