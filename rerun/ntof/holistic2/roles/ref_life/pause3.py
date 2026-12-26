"""pause3.py -- amplitudes with errors for 28Al + 27Mg + slow activity (free half-life), limits on 38Cl and 116mIn, arms -> pause3.csv"""
from pause2 import *
def lin(a,r,e,hs): A=np.c_[np.ones(len(a)),*[2**(-(a-60)/h) for h in hs]]/e[:,None]; C=np.linalg.pinv(A.T@A); p=C@A.T@(r/e); return p,np.sqrt(np.diag(C)),((r/e-A@p)**2).sum()
D={n:cut(n) for n in SET}; H=np.geomspace(20,900,60); tot=0; print('slow half-life, free, common to all bands')
for n,pre in(('29 July',[]),('6 Aug',[2.245,9.44])):
    c=np.array([sum(lin(*d,pre+[h])[2] for d in D[n]) for h in H]); tot=tot+c; k=H[c<c.min()+1]; print(n,f'{H[c.argmin()]:.0f} min ({k[0]:.0f}-{k[-1]:.0f}) chi2 {c.min():.0f}; at 37 {np.interp(37.2,H,c):.0f}, 54 {np.interp(54.3,H,c):.0f}, 110 {np.interp(109.6,H,c):.0f}, 155 {np.interp(154.7,H,c):.0f}, 898 {c[-1]:.0f}')
k=H[tot<tot.min()+1]; print(f'both: {H[tot.argmin()]:.0f} ({k[0]:.0f}-{k[-1]:.0f})')
rows=[]
for X in('56Mn','41Ar'):
    for i,b in enumerate(B):
        p,s,c=lin(*D['6 Aug'][i],[2.245,9.44,T[X]]); q,u,c2=lin(*D['29 July'][i],[T[X]]); rows.append(dict(X=X,band=b[0],Mg27=p[2],eMg=s[2],slow_Aug=p[3],e1=s[3],slow_Jul=q[1],e2=u[1],chi2=c+c2))
R=pd.DataFrame(rows); print(R.round(1).to_string()); R.to_csv('pause3.csv',index=False); print(R.groupby('X').chi2.sum())
for extra in('38Cl','116mIn','11C','24Na'):
    a=sum(1 for _ in B); out=[]
    for i,b in enumerate(B): p,s,_=lin(*D['6 Aug'][i],[2.245,9.44,154.7,T[extra]]); q,u,_=lin(*D['29 July'][i],[154.7,T[extra]]); out.append(f'{b[0]} {p[4]:.1f}+-{s[4]:.1f} / {q[2]:.1f}+-{u[2]:.1f}')
    print(extra,'with 56Mn:',' | '.join(out))
for a in range(4):
    d=cut('6 Aug',[a]); w=[lin(*d[i],[2.245,9.44,154.7]) for i in range(9)]; d2=cut('29 July',[a]); v=[lin(*d2[i],[154.7]) for i in range(9)]; print('arm','ABCD'[a],'27Mg walls %.1f+-%.1f'%(sum(x[0][2] for x in w[:5]),sum(x[1][2]**2 for x in w[:5])**.5),'slow walls Aug %.1f+-%.1f Jul %.1f+-%.1f'%(sum(x[0][3] for x in w[:5]),sum(x[1][3]**2 for x in w[:5])**.5,sum(x[0][1] for x in v[:5]),sum(x[1][1]**2 for x in v[:5])**.5),'slow plastics Aug %.1f+-%.1f Jul %.1f+-%.1f'%(sum(x[0][3] for x in w[5:]),sum(x[1][3]**2 for x in w[5:])**.5,sum(x[0][1] for x in v[5:]),sum(x[1][1]**2 for x in v[5:])**.5))
