"""elem.py -- spectrum 1-9 MeV, all bars and times, templates by element. 3 % bin error for the response; Al fixed, then free; groups."""
from dm import *; from scipy.optimize import nnls,lsq_linear; np.set_printoptions(linewidth=200,precision=2,suppress=True)
cap=lambda *Z:(lambda x:(x['kind']==1)&np.isin(x['Z'],Z)); known=[1,13,26,24,28,29,14,5,7,18]
E=dict(H=cap(1),Al=cap(13),FeCrNi=cap(26,24,28),Cu=cap(29),Si=cap(14),B=cap(5),NAr=cap(7,18),other=lambda x:~((x['kind']==1)&np.isin(x['Z'],known))); out=[]
GR=dict(H=['H'],Al=['Al'],heavy=['FeCrNi','Cu'],mid=['Si','B','NAr','other']); G2=dict(H=['H'],hard=['Al','FeCrNi','Cu'],mid=['Si','B','NAr','other']); G3=dict(H=['H'],rest=['Al','FeCrNi','Cu','Si','B','NAr','other'])
def fit(D,VD,T,V,names,fix=(),sys=.03):
    y=D-sum((T[n] for n in fix),0*D); f=np.ones(len(names)); 
    for _ in range(4):
        v=VD+(sys*D)**2+sum(V[n]*k*k for n,k in zip(names,f))+sum((V[n] for n in fix),0*D); A=np.array([T[n] for n in names]); r=nnls((A/np.sqrt(v)).T,y/np.sqrt(v)); f=r[0]
    C=np.linalg.pinv((A/v)@A.T); return f,np.sqrt(np.diag(C)),r[1]**2,C
S={}
for per in RUN:
  for sc in(1.,.95,1.05):
    D,VD=data(per,sc); D,VD=D.sum((0,1)),VD.sum((0,1)); T,V={},{}
    for n,m in E.items(): a,b=temp(per,m); T[n],V[n]=a.sum((0,1)),b.sum((0,1))
    def grp(g): return {k:sum(T[n] for n in l) for k,l in g.items()},{k:sum(V[n] for n in l) for k,l in g.items()}
    if sc==1.:
        S[per]=(D,VD,T,V); print('==',per,'soft/hard by element',{n:(round(T[n][SO].sum()),round(T[n][HA].sum())) for n in E})
        f,e,c,C=fit(D,VD,T,V,[n for n in E if n!='Al'],('Al',)); print('  eight, Al = 1:',dict(zip([n for n in E if n!='Al'],[f'{a:.1f}+-{b:.1f}' for a,b in zip(f,e)])),'chi2 %.0f'%c)
        f,e,c,C=fit(D,VD,T,V,list(E)); R=C/np.outer(e,e); print('  eight, free  :',dict(zip(E,[f'{a:.1f}+-{b:.1f}' for a,b in zip(f,e)])),'chi2 %.0f / 11'%c,' corr Al-FeCrNi %.2f Al-Cu %.2f Si-other %.2f'%(R[1,2],R[1,3],R[4,7]))
        for n in E:
            if n in('H',): continue
            r=[m for m in E if m not in(n,'H')]; TT={'H':T['H'],n:T[n],'r':sum(T[m] for m in r)}; VV={'H':V['H'],n:V[n],'r':sum(V[m] for m in r)}; f,e,c,_=fit(D,VD,TT,VV,['H',n],('r',)); print(f'     only {n:7s} raised: H {f[0]:.2f}, {n} {f[1]:.1f}+-{e[1]:.1f}, chi2 {c:.0f} / 17')
    for nm,g in(('H | Al | Fe Cu Cr Ni | rest',GR),('H | Al Fe Cu Cr Ni | rest',G2),('H | all others',G3)):
        TT,VV=grp(g); f,e,c,C=fit(D,VD,TT,VV,list(g)); print('  scale',sc,nm.ljust(28),' '.join(f'{k} {a:.2f}+-{b:.2f}' for k,a,b in zip(g,f,e)),'chi2 %.0f / %d'%(c,len(D)-len(g)))
np.savez('elem_plot.npz',**{f'{p}_{k}':v for p in S for k,v in (('D',S[p][0]),*((n,S[p][2][n]) for n in E))})
