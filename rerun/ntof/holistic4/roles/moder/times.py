"""times.py -- T2: the excess (data - Geant4 - edge with lead) in nine time bins for four classes, and the time shapes: beam flux delayed by tau, 1/v, Geant4's own captures. -> times.csv, timefit.csv
classes: H (hydrogen from a fit h(t) H + k(t) Fe-like + rest in every bin, nuisances of spec1 fixed), extra (the same fit), soft 1-1.75, wall (3-8 MeV with a wall pulse, six bars), hard 3-7, hard6 (3-8 all, six bars)"""
import os,sys,numpy as np,pandas as pd
import spec1 as S; Z=S.Z; EB=S.EB; T=Z['T']; PER=S.PER; F=S.F
sys.path.insert(0,'../response'); os.chdir('../response'); import resp as RP; sys.path.insert(0,'../hard'); os.chdir('../hard'); from lib import *; X={s:loadmc(s) for s in('none','B4C','3He','E_none','E_3He')}; os.chdir('../moder')
Z=S.Z; EB=S.EB; T=Z["T"]; PER=S.PER; F=S.F; nT=len(T)-1; PR=dict(none='none',B4C='pre',**{'3He':'pre','prod':'prod'}); WL=pd.read_csv('../../holistic2/escale/tables/wall.csv').set_index('grp'); AW=dict(A=29.,B=37.,C=40.,D=40.); six=['A1','A2','B2','C1','C2','D1']; RP_={}
O={}   # class -> per -> (excess, var, g4)
def put(c,p,d,v,g,vg,e,ve,dg): O[c,p]=dict(m=d-g-e,v=v+vg+ve,g=g,e=e,dg=dg)
for p in PER:
    E='E_3He' if p=='3He' else 'E_none'
    for c,(a,b) in dict(soft=(0,3),step=(3,6),hard=(8,24),h79=(24,32)).items():
        f=lambda k,i=0:Z[k][i][:,:,a:b].sum((0,2)); d=lambda k:Z[k][:,:,a:b].sum((0,2)); put(c,p,d(f'D_{p}_0'),d(f'V_{p}_0'),f(f'H_{p}')+f(f'N_{p}'),f(f'H_{p}',1)+f(f'N_{p}',1),f(E),f(E,1),(d(f'D_{p}_p')-d(f'D_{p}_m'))/4*2.5)
# hydrogen and extra per time bin
def tfit(src,edge='lead'):
    R,C,n=S.fit(src,edge); g0,b,w=R.x[-3:]; c=S.c; out={}
    for i,p in enumerate(PER):
        E={'lead':'E_3He' if p=='3He' else 'E_none','nolead':'E_nopb'}[edge]; o=[]
        for j in range(nT):
            def one(G,ed=1.):
                D0,Dp,Dm=[Z[f'D_{p}_{k}'][:,j].sum(0) for k in '0pm']; D=D0+(Dp-Dm)/.04*G+(Dp+Dm-2*D0)/2/.0004*G*G; h,n_,e=[Z[k][0][:,j].sum(0) for k in(f'H_{p}',f'N_{p}',E)]; v=sum(Z[k][1][:,j].sum(0) for k in(f'H_{p}',f'N_{p}',E))+Z[f'V_{p}_0'][:,j].sum(0)
                x=n_ if src=='mix' else F.tmpl(src)*(Z[f'N_{p}'][0][...,8:24].sum()/F.tmpl(src)[8:24].sum())/9; q=S.reb; s=np.sqrt(q(v)+(.03*q(D))**2); A=np.array([q(S.wd(h,w)),q(S.wd(x,w))])/s; r=(q(D)-q(S.wd(n_+ed*e,w)))/s; cv=np.linalg.inv(A@A.T); a=cv@A@r; c2=((r-a@A)**2).sum(); return (a[0]-1)*h.sum(),cv[0,0]**.5*h.sum()*max(1,(c2/14)**.5),h.sum(),a[1]*x[8:24].sum(),cv[1,1]**.5*x[8:24].sum()*max(1,(c2/14)**.5),a[0]
            G=.025*g0+.015*b*(c-3)/5; z=one(G); u,l=one(G+.0125),one(G-.0125); eu,el=one(G,1.2),one(G,.8); o.append([z[0],z[1],z[2],z[3],z[4],(u[0]-l[0])/2,(u[3]-l[3])/2,(eu[0]-el[0])/2,(eu[3]-el[3])/2,z[5]])
        out[p]=np.array(o)
    return out
for src in('Fe','Cl','mix'):
    q=tfit(src)
    for p in PER: a=q[p]; O['H '+src,p]=dict(m=a[:,0],v=a[:,1]**2+a[:,7]**2,g=a[:,2],e=0*a[:,0],dg=a[:,5],h=a[:,9]); O['extra '+src,p]=dict(m=a[:,3],v=a[:,4]**2+a[:,8]**2,g=0*a[:,2],e=0*a[:,0],dg=a[:,6])
# wall-tagged
PL={}; RR={'none':([224345,224347,224349,224353],.154),'B4C':([224450,224451,224452,224453,224454],.314),'3He':([224456,224457,224462,224464,224467],.9),'prod':([224570],1.)}
for per,(rs,_) in RR.items():
    L=[];Q=0
    for r in rs: z=np.load(f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'); b=z['bunches']; q=b[:,1]/7e12; Q+=q[q>.1].sum(); p=z['P']; L.append(p[np.isin(p['bunch'],b[q>.1,0])])
    PL[per]=(np.concatenate(L),Q)
def pairs(per,b,t):
    p,Q=PL[per]; q=p[(p['arm']=='ABCD'.index(b[0]))&(p['bar']==int(b[1]))&(p['w1']+p['w2']>=AW[b[0]])]; h,x=np.histogram(q['dt'][q['t']>2],np.arange(-100,101,2)); c=x[h.argmax()]+1; c=np.median(q['dt'][(q['t']>2)&(np.abs(q['dt']-c)<8)]); e=RP.light(q['p'],b,PR[per]); o=[]
    for s in(0,60,-60): k=np.abs(q['dt']-c-s)<12; _,i=np.unique(np.stack([q['bunch'][k],np.round(q['t'][k]*1e4),q['p'][k]],1),axis=0,return_index=True); u=(e[k][i]>3)&(e[k][i]<8); o.append(np.histogram(q['t'][k][i][u],t)[0].astype(float))
    return (o[0]-(o[1]+o[2])/2)/Q,(o[0]+(o[1]+o[2])/4)/Q/Q
rng=np.random.default_rng(4)
def simw(x,wall):
    o=np.zeros((2,nT)); k=(x['ms']>T[0])&(x['ms']<T[-1])&(x['kind']!=3)
    for b in six:
        q=np.flatnonzero(k&(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1.)); e0=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e0*2).astype(int),23)],1.)
        for _ in range(8):
            e=smear(e0,rng.normal(size=len(q)),*RP.ab(b)); m=(e>3)&(e<8)
            if wall: G=np.stack([np.where(x['g'][q,i]>1e-3,smear(np.maximum(x['g'][q,i],1e-3),rng.normal(size=len(q)),WL.a[b[0]+str(i+1)],WL.b[b[0]+str(i+1)]),0)*WL.k[b[0]+str(i+1)] for i in range(4)],1).max(1); m&=G>AW[b[0]]
            o[0]+=np.histogram(x['ms'][q][m],T,weights=w[m])[0]/8; o[1]+=np.histogram(x['ms'][q][m],T,weights=w[m]**2)[0]/8
    return o
L=np.array([32.,79.]); fl=np.array([ex(a,c) for a,c in zip(T[:-1],T[1:])])/ex(*L); I6=[BARS.index(b) for b in six]
for p in PER:
    d=v=0
    for b in six: a,e=pairs(p,b,T); l,_=pairs('prod',b,L); d=d+a-RR[p][1]*l[0]*fl; v=v+e
    E='E_3He' if p=='3He' else 'E_none'; g,e=simw(X[p],1),simw(X[E],1); put('wall',p,d,v,g[0],g[1],e[0],e[1],.05*d)
    g,e=simw(X[p],0),simw(X[E],0); D=Z[f'D_{p}_0'][I6][:,:,8:28].sum((0,2)); put('hard6',p,D,Z[f'V_{p}_0'][I6][:,:,8:28].sum((0,2)),g[0],g[1],e[0],e[1],(Z[f'D_{p}_p']-Z[f'D_{p}_m'])[I6][:,:,8:28].sum((0,2))/4*2.5)
from ear2_beam import flux
NF,EF=flux.per_pulse(); C=np.r_[0,np.cumsum(NF)]; t=np.geomspace(.05,60,6000); En=.5*1.67493e-27*(19.5/(t*1e-3))**2/1.602e-19; n=-np.diff(np.interp(np.log(En),np.log(EF),C)); tm=(t[1:]*t[:-1])**.5
def shape(a=0,tau=0):
    w=n*tm**a; H=lambda tt:np.histogram(tt,T,weights=w)[0]
    if not tau: return H(tm)
    q=(np.arange(60)+.5)/60; return sum(H(tm-tau*np.log(1-u)) for u in q)/60
def chi(o,s,f):
    V=np.diag(o['v']+(f*o['g'])**2+(.2*o['e'])**2)+np.outer(o['dg'],o['dg']); I=np.linalg.inv(V); s=s/s.sum(); a=s@I@o['m']/(s@I@s); return (o['m']-a*s)@I@(o['m']-a*s),a,(s@I@s)**-.5
TAU=(0,.05,.1,.15,.2,.3,.4,.5,.7,1,1.5,2,3); R=[]; Q=[]; SH={x:shape(0,x) for x in TAU}; inv_v=shape(1)
for (c,p),o in O.items():
    f=.05 if c in('soft','step') or c.startswith('H') else .10
    for j in range(nT): Q.append(dict(cls=c,per=p,t0=T[j],m=o['m'][j],e=np.sqrt(o['v'][j]+(f*o['g'][j])**2+(.2*o['e'][j])**2+o['dg'][j]**2),g4=o['g'][j],edge=o['e'][j],h=o.get('h',np.full(nT,np.nan))[j]))
    x=[chi(o,SH[u],f)[0] for u in TAU]; b=int(np.argmin(x)); ok=[u for u,y in zip(TAU,x) if y<x[b]+4]; g=Z[f'H_{p}'][0].sum((0,2)); nn=Z[f'N_{p}'][0][...,8:24].sum((0,2)); c0,a0,e0=chi(o,SH[TAU[b]],f); R.append(dict(cls=c,per=p,amount=a0,err=e0,sum=o['m'].sum(),tau=TAU[b],tau95=f'{min(ok)}-{max(ok)}',best=x[b],flat=x[0],t05=x[TAU.index(.5)],t1=x[TAU.index(1)],inv_v=chi(o,inv_v,f)[0],G4hyd=chi(o,g,f)[0],G4other=chi(o,nn,f)[0],zero=chi(o,SH[0]*0+1,f)[0]+0 if 0 else o['m']@np.linalg.inv(np.diag(o['v']+(f*o['g'])**2+(.2*o['e'])**2)+np.outer(o['dg'],o['dg']))@o['m']))
Q=pd.DataFrame(Q); Q.to_csv('times.csv',index=False); R=pd.DataFrame(R); R.to_csv('timefit.csv',index=False); pd.set_option('display.width',240); print(R.round(1).to_string())
print(Q[Q.cls.isin(['H Fe'])].pivot(index='t0',columns='per',values='h').round(2).to_string()); fl_=SH[0]/1e5
print('per 1e5 beam neutrons'); print(Q[Q.cls.isin(['H Fe','soft','wall','hard'])].assign(r=lambda q:[f'{a/fl_[list(T).index(u)]:.2f}+-{b/fl_[list(T).index(u)]:.2f}' for a,b,u in zip(q.m,q.e,q.t0)]).pivot(index='t0',columns=['cls','per'],values='r').to_string())
