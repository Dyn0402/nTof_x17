"""k3.py -- decays (kind 3, mostly 12B) inside Geant4's 'captures' and 'edge' although 12B is subtracted from the data: size per time bin; corrected late ratios with every number computed"""
exec(open('joint.py').read().split("for q,qn in")[0])
import pandas as pd
def cnt(x,TT,lo,hi,sel):
    O=np.zeros((2,len(TT)-1)); r=np.random.default_rng(1)
    for b in BARS:
        q=np.flatnonzero(sel&(x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)&(x['ms']>TT[0])&(x['ms']<TT[-1])); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.)
        for _ in range(10): v=smear(e,r.normal(size=len(e)),*RP.ab(b)); k=(v>lo)&(v<hi); O[0]+=np.histogram(x['ms'][q][k],TT,weights=w[k])[0]/10; O[1]+=np.histogram(x['ms'][q][k],TT,weights=w[k]**2)[0]/10
    return O
TE_=np.array([1.0079,3.6,5,7,9,11,14,17,20,25,30,40,52]); Y={}
for nm,lo,hi in(('low',1,2.5),('hard',3,7)):
    print(nm,'bins',TE_)
    for s in('none','B4C','3He','E_none','E_3He','E_nopb'):
        x=X[s]; a=cnt(x,TE_,lo,hi,x['kind']!=3); b=cnt(x,TE_,lo,hi,x['kind']==3); Y[nm,s]=(a,b); u=x['kind']==3; print(f'{s:7} others {a[0].round(1)}  decays {b[0].round(2)} +- {np.sqrt(b[1]).round(2)}',dict(zip(*np.unique(x['Z'][u],return_counts=True))))
x=X['3He']; dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3; dat=dict(low=[(34.21,.6),(12.42,.45),(7.12,.55),(1.25,.4)],hard=[(9.57,.9),(3.38,.7),(1.93,.9),(.51,.6)]); fit=dict(low=[33.55,11.90,6.41,.82],hard=[10.42,4.05,2.86,1.08])
R=[]
for nm,lo,hi in(('low',1,2.5),('hard',3,7)):
    di,wa=cnt(x,TE_,lo,hi,(dl<=1)&(x['kind']!=3)),cnt(x,TE_,lo,hi,(dl>1)&(x['kind']!=3)); ed,edd=Y[nm,'E_3He']; de3=Y[nm,'3He'][1]
    for i in range(4):
        j=8+i; d,ee=dat[nm][i]; g=.97*(di[0,j]+wa[0,j])+ed[0,j]; eg=np.sqrt(di[1,j]+wa[1,j]+ed[1,j]); R.append(dict(win=nm,t0=TE_[j],t1=TE_[j+1],data_bunch=d,data_fit=fit[nm][i],e=ee,direct=di[0,j],wand=wa[0,j],edge=ed[0,j],decays=edd[0,j]+de3[0,j],G4=g,eG4=eg,r_bunch=d/g,r_fit=fit[nm][i]/g,err=d/g*np.hypot(ee/d,eg/g),r_with_decays=fit[nm][i]/(g+edd[0,j]+de3[0,j]),**{f'W_P{P}':(d-ed[0,j]-.97*P*di[0,j])/(.97*wa[0,j]) for P in(1.6,1.,.5)}))
R=pd.DataFrame(R); R.to_csv('late_final.csv',index=False); print(R.round(2).to_string())
