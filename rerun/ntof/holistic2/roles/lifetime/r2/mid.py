"""mid.py -- does the 114 min half-life depend on the middle component? 28Al + middle + slow, both pauses, nine bands (middle also in the pause of 29 July) -> mid.csv"""
from pause2 import *
DD={n:cut(n) for n in SET}
def lin(d,hs): A=np.c_[np.ones(len(d[0])),*[2**(-(d[0]-60)/h) for h in hs]]/d[2][:,None]; y=d[1]/d[2]; p=np.linalg.lstsq(A,y,rcond=None)[0]; C=np.linalg.inv(A.T@A); return p,np.sqrt(np.diag(C)),((y-A@p)**2).sum()
def nn(d,hs): A=np.c_[np.ones(len(d[0])),*[2**(-(d[0]-60)/h) for h in hs]]/d[2][:,None]; x,r=nnls(A,d[1]/d[2]); return r*r
R=[]; H=np.geomspace(70,260,40)
for lab,m in(('27Mg',[9.435]),('11C',[20.36]),('128I',[25.]),('27Mg+11C',[9.435,20.36]),('27Mg+128I',[9.435,25.])):
    f=lambda s,fn=nn:sum(fn(d,[2.245]+m+[s]) for d in DD['6 Aug'])+sum(fn(d,m+[s]) for d in DD['29 July']); c=np.array([f(h) for h in H]); i=c.argmin(); k=H[c<c[i]+1]; r=dict(middle=lab,slow=H[i],lo=k[0],hi=k[-1],chi2=c[i],chi2_41Ar=f(109.6),chi2_56Mn=f(154.7)); R.append(r); print({a:(b if isinstance(b,str) else round(float(b),1)) for a,b in r.items()})
pd.DataFrame(R).to_csv('mid.csv',index=False); print('amplitudes with 56Mn and 11C (6 Aug / 29 July), Hz at 60 min')
sp=[]
for i,b in enumerate(B): p,e,_=lin(DD['6 Aug'][i],[2.245,20.36,154.7]); q,u,_=lin(DD['29 July'][i],[154.7]); q2,u2,_=lin(DD['29 July'][i],[20.36,154.7]); print(f'{b[0]:10s} 11C {p[2]:.1f}+-{e[2]:.1f} / {q2[1]:.0f}+-{u2[1]:.0f}; 56Mn {p[3]:.1f}+-{e[3]:.1f} / {q2[2]:.1f}+-{u2[2]:.1f}')
