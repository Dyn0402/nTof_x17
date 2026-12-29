"""cand.py -- missing hard pulses (early2.data - Geant4 - edge) by target, time, arm against sources in the hall; factors, neutron budget, chi2 -> cand.csv, arms.csv, eff.csv"""
import sys,os; sys.path.insert(0,'../response'); _tc=__import__('pandas').DataFrame.to_csv; import pandas as pd; pd.DataFrame.to_csv=lambda *a,**k:None
_c=os.getcwd(); os.chdir('../response'); import early2 as E2; os.chdir(_c); pd.DataFrame.to_csv=_tc; import numpy as np
P3=('none','B4C','3He'); T=E2.T; win=E2.WIN['hard']; D={}
for lead in(1,0):
    for p in P3:
        d,v=E2.data(p,win,E2.mnew()); u,_=E2.data(p,win,E2.mnew(1.02)); l,_=E2.data(p,win,E2.mnew(.98)); g,vg=E2.MS['new'][p]['hard']; e,ve=E2.MS['new']['E_nopb' if not lead else 'E_3He' if p=='3He' else 'E_none']['hard']; D[lead,p]=dict(m=d-g-e,v=v+vg+ve,dg=(u-l)/4*2.5,d=d,g=g,e=e)
ARM=[[i for i,b in enumerate(E2.BARS) if b[0]==a] for a in 'ABCD']; print('bars',E2.BARS)
tot=lambda q,k='m':q[k].sum()
def cov(lead,f,n):   # covariance of a set of sums over (target, bars, bins): stat + gain 2.5 % (full correlation) + 8 % of the edge + 8 % of Geant4 per target (assumed: field, flux)
    pass
MISS={(L,p):(tot(q),np.sqrt(q['v'].sum()+q['dg'].sum()**2+(.08*q['g'].sum())**2+(.2*q['e'].sum())**2)) for (L,p),q in D.items()}; print({k:(round(a),round(b)) for k,(a,b) in MISS.items()})
A=pd.read_csv('parts_all.csv'); t=pd.read_parquet('tal.parquet'); t=t[(t.kind==1)&t.tb.between(25,35)]
# time shape: tally bins 8 per decade from 1 us -> bins of T by log interpolation
edge=10**((np.arange(25,37)-1)/8.)/1e3
def tshape(names,Z,p):
    q=t[(t.per==p)&t.name.isin(names)&(t.Z.isin(Z))].groupby('tb').w.sum().reindex(range(25,36)).fillna(0).to_numpy(); c=np.r_[0,np.cumsum(q)]; return np.diff(np.interp(np.log(T),np.log(edge),c))
FE=[26,28,24,25]; C={}
for g in A[(A.Z==26)&(A.hard>0)].groupby('grp').hard.sum().sort_values(ascending=False).index: C['Fe '+g]=(g,FE)
C['Cu cables >1.3 m']=('cables >1.3 m',[29]); C['all of concrete (field x)']=('concrete',None); C['all of hall >1.3 m (field x)']=('HALL',None); C['Fe hall >1.3 m']=('HALL',FE)
HALL=['concrete','crane','iron >1.3 m','electronics >1.3 m','cables >1.3 m','aluminium >1.3 m','other >1.3 m','plastics >1.3 m','beam dump','dump','collimator (floor shaft)','collimator >1.3 m']
X={}; H3='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'
for p,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    x=dict(np.load(H3+f'full_{s}.npz',allow_pickle=True)); k=x['kind']==1; X[p]=pd.DataFrame(dict(name=x['names'].astype(str)[x['nm'][k]],Z=x['Z'][k],e=x['e'][k],w=x['w'][k],arm=np.array(list('DBAC'))[x['arm'][k]],d=np.linalg.norm(np.c_[x['x'],x['y'],x['z']][k]-[-12,-35,-6],axis=1)))
absn=t.groupby('per').w.sum(); R=[]; AR=[]
arm_m={}
for L in(1,0):
    for p in P3:
        q=D[L,p]; a=np.array([q['m'][i].sum() for i in ARM]); ea=np.array([np.sqrt(q['v'][i].sum()+q['dg'][i].sum()**2+(.05*q['g'][i].sum())**2) for i in ARM]); arm_m[L,p]=(a,ea); AR.append(dict(src='missing',lead=L,per=p,**{x:a[i]/a.sum() for i,x in enumerate('ABCD')},**{'e'+x:ea[i]/a.sum() for i,x in enumerate('ABCD')}))
for nme,(g,Z) in C.items():
    s=A[A.grp.isin(HALL) if g=='HALL' else A.grp==g]; nn={p:s[s.per==p].name.unique() for p in P3}; r=dict(src=nme); zz=Z or list(range(1,100)); s=s[s.Z.isin(zz)]
    h=np.array([s[s.per==p].hard.sum() for p in P3]); v=np.array([s[s.per==p].v.sum() for p in P3]); c=np.array([s[s.per==p].cap.sum() for p in P3]); st=np.array([s[s.per==p].step.sum() for p in P3]); r.update({f'h_{p}':h[i] for i,p in enumerate(P3)}); r.update({f'c_{p}':c[i] for i,p in enumerate(P3)})
    eff=h.sum()/c.sum(); r['eff1e6']=eff*1e6; hh=c*eff   # smoothed with captures
    for L in(1,0):
        m=np.array([MISS[L,p][0] for p in P3]); e=np.array([MISS[L,p][1] for p in P3]); a=(m*hh/e**2).sum()/(hh**2/e**2).sum(); r[f'x{L}']=1+a; r[f'chi2t{L}']=(((m-a*hh)/e)**2).sum()
        for i,p in enumerate(P3): r[f'need{L}_{p}']=1+m[i]/hh[i]; r[f'frac{L}_{p}']=m[i]/eff/absn[p]
        r[f'step{L}_3He']=a*st[2]
        for p in P3:
            q=D[L,p]; mt=q['m'].sum(0); sh=tshape(nn[p],zz,p); sh=sh/sh.sum(); V=np.diag(q['v'].sum(0)+(.10*q['g'].sum(0))**2+(.2*q['e'].sum(0))**2)+np.outer(q['dg'].sum(0),q['dg'].sum(0)); I=np.linalg.inv(V); aa=sh@I@mt/(sh@I@sh); r[f'chi2time{L}_{p}']=(mt-aa*sh)@I@(mt-aa*sh)
    y=pd.concat([X[p][X[p].name.isin(nn[p])&X[p].Z.isin(zz)&(X[p].e>1)&(X[p].Z!=1)] for p in P3]); w=y.groupby('arm').w.agg(['sum',lambda v:(v**2).sum()]).reindex(list('ABCD')).fillna(0).to_numpy(); S=w[:,0].sum()
    if S>0:
        f=w[:,0]/S; ef=np.sqrt(w[:,1])/S; AR.append(dict(src=nme,lead=-1,per='all',**{x:f[i] for i,x in enumerate('ABCD')},**{'e'+x:ef[i] for i,x in enumerate('ABCD')}))
        for L in(1,0):
            for p in P3: a,ea=arm_m[L,p]; vv=ea**2+(a.sum()*ef)**2; k=(a*f/vv).sum()/(f**2/vv).sum(); r[f'chi2arm{L}_{p}']=((a-k*f)**2/vv).sum()
    R.append(r)
R=pd.DataFrame(R); R.to_csv('cand.csv',index=False); AR=pd.DataFrame(AR); AR.to_csv('arms.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',60)
print('absorbed by capture, all places',absn.round(0).to_dict()); print(R.set_index('src').T.round(1).to_string()); print(AR.round(3).to_string())
# efficiency per capture against distance (3 targets pooled): hard = k/d^2
E=A[(A.Z.isin([26,29]))&(A.cap>0)].copy(); E['bin']=pd.cut(E.d,[0,700,1000,1300,1700,2300,3200,4000,6000]); Y=E.groupby(['Z','bin'],observed=True).agg(cap=('cap','sum'),hard=('hard','sum'),v=('v','sum')); Y['d']=E.groupby(['Z','bin'],observed=True).apply(lambda g:np.average(g.d,weights=g.cap),include_groups=False)/1000; Y['eff1e6']=Y.hard/Y.cap*1e6; Y['e']=Y.v**.5/Y.cap*1e6; Y['k_1e6m2']=Y.eff1e6*Y.d**2; Y.to_csv('eff.csv'); print(Y.round(2).to_string())
np.savez('missing.npz',**{f'{L}_{p}_{k}':q[k] for (L,p),q in D.items() for k in('m','v','dg','g','e','d')},T=T)
print('time shares, missing (lead) and sources, 3 targets; bins',T)
for p in P3:
    m=D[1,p]['m'].sum(0); print(p,'missing',(m/m.sum()).round(3),'+-',(np.sqrt(D[1,p]['v'].sum(0)+(.1*D[1,p]['g'].sum(0))**2)/m.sum()).round(3),'G4 all hard',(D[1,p]['g'].sum(0)/D[1,p]['g'].sum()).round(3))
    for nme,(g,Z) in (('Fe hall',C['Fe hall >1.3 m']),('Fe pipe',C['Fe beam pipe'])):
        s=A[(A.per==p)&(A.grp.isin(HALL) if g=='HALL' else A.grp==g)]; sh=tshape(s.name.unique(),Z,p); print('   ',nme,(sh/sh.sum()).round(3))
for k in('step','soft','hard'): 
    for p in P3: d=E2.data(p,E2.WIN[k],E2.mnew())[0].sum(); g=E2.MS['new'][p][k][0].sum(); e=E2.MS['new']['E_3He' if p=='3He' else 'E_none'][k][0].sum(); print(k,p,'data %.0f G4 %.0f edge %.0f excess %.0f'%(d,g,e,d-g-e))
B=A[(A.per=='3He')&A.Z.isin([26])&(A.d>1300)].sort_values('cap',ascending=False)[['name','tag','mat','kg','d','cap','hard']].head(25); print(B.round(1).to_string())
B=A[(A.per=='3He')&A.Z.isin([26])&(A.d>1300)].sort_values('hard',ascending=False)[['name','tag','mat','kg','d','cap','hard']].head(12); print(B.round(1).to_string())
