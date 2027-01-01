"""mono.py -- one photon of fixed energy, per place: single spectrum against the missing singles, partner chi2 (3He) ; and off-capsule tracks per hard pulse -> mono.csv"""
from spec1 import *; J=json.load(open('cmp.json')); O=[]; Q=np.r_[0:4,5]
for c_ in('near','mid','shell','h1'):
    sel=cl==c_; i=np.flatnonzero(sel)
    for E in(4.1,5.1,6.1,7.1,7.6,8.1,9.1,10.1):
        n,B,S=m.mix(('1',E),sel); x,b=shares(n,B+S,NB); x,b=v9(x),v9(b); y=np.einsum('p,pjk,j->k',m.w[i],Pt[i],spec(('1',E))[0]); v=np.array([y[k].sum() for k in kk]); v/=v[4:].sum(); r=dict(E=E,place=c_,share=100*x.sum(),err=100*(b@M9[-1]).std(),P57=v[5],W=v[0])
        for p in J: a,s=Y[p]; r['spec '+p]=(((a-v)[Q])**2/(s[Q]**2+(.1*v[Q])**2)).sum(); d=np.array(J[p]['sm'])-x; r['part '+p]=d@np.linalg.solve(np.array(J[p]['C'])+np.cov(b.T)+SYS**2*np.outer(x,x),d)
        O.append(r)
O=pd.DataFrame(O); O.to_csv('mono.csv',index=False); print(O.round(2).to_string())
