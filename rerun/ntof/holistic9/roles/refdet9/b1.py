import pandas as pd,numpy as np,re
T=pd.read_csv('eff.csv'); T=T[T.tag=='loose']; T['when']=pd.to_datetime(T.acq.str.extract(r'__(\d{6}_\d\dH\d\d)')[0],format='%y%m%d_%HH%M'); g=pd.read_csv('../gainmem/gain_model.csv'); print('gain model',pd.to_datetime(g.u.iloc[[0,-1]],unit='s').tolist())
T['u']=(T.when-pd.Timestamp(0)).dt.total_seconds()-7200
for a in 'ACD': m=T.ch==a; T.loc[m,'lng']=np.interp(T.u[m],g.u,g[a],left=np.nan,right=np.nan)
S={'run_161':'161','run_71':'76','run_75':'76','run_76':'76'}; T['grp']=T.run.map(S)
print(T[T['view']=='x'].groupby(['run','ch']).lng.agg(['min','mean','max','size']).round(3).to_string())
def rat(q,lo,hi,rng=None):
    f=lambda V:(q[q.Vm.isin(V)])
    def m(z,w=None): n=z.non.to_numpy()*(1 if w is None else w); return (z.eff*n).sum()/n.sum() if n.sum() else np.nan
    A,B=[f([v]) for v in lo],[f([v]) for v in hi]; r=lambda W:np.mean([m(z,W(z)) for z in A])/np.average([m(z,W(z)) for z in B],weights=[z.non.sum() for z in B]); c=r(lambda z:None)
    b=[r(lambda z:rng.multinomial(len(z),np.ones(len(z))/len(z))) for _ in range(500)]; return c,np.nanstd(b),[len(z) for z in A+B]
rng=np.random.default_rng(1); T=T[T.ch!='B']
for nm,ch,v,gr,lo,hi in (('A161','A','xy','161',[540.],[550.,560.,570.]),('A76','A','xy','76',[540.],[550.,560.]),('C','C','xy','76',[520.,530.],[540.,550.,560.]),('D','D','y','76',[520.],[540.,550.,560.])):
    q=T[(T.ch==ch)&(T['view']==v)&(T.grp==gr)]; c,e,n=rat(q,lo,hi,rng); se=np.sqrt(sum(((q[q.Vm==V].err*q[q.Vm==V].non)**2).sum()/q[q.Vm==V].non.sum()**2 for V in lo[:1]))
    lv=[q[q.Vm.isin(V)].lng.mean() for V in (lo,hi)]; dv=(q[q.Vm.isin(hi)].eff.mean()-q[q.Vm.isin(lo)].eff.mean())
    lo2=q[q.Vm==min(lo)-10]; prod=T[(T.ch==ch)&(T['view']==v)&(T.grp.isna())]; print(nm,'ratio %.3f +- %.3f (files)'%(c,e),'files',n,'stat of low point %.3f'%se,'mean ln gain memory low/high',np.round(lv,3),'production state',round(prod.lng.mean(),3),'eff production',round(np.average(prod.eff,weights=prod.non),3),len(prod))
    e_=q.groupby('Vm').apply(lambda z:np.average(z.eff,weights=z.non),include_groups=False).round(3); print('   ',e_.to_dict())
# slope bias: regress memory lng on V inside each scan
for r in ('run_71','run_75','run_76','run_161'):
    for ch in 'ACD':
        q=T[(T.run==r)&(T.ch==ch)&(T['view']=='x')&T.lng.notna()&T.Vm.between(515,565)]
        if q.Vm.nunique()>2: c=np.polyfit(q.Vm/10,q.lng,1); print(r,ch,'false slope per 10 V %.4f'%c[0],'spread of memory %.3f'%q.lng.std(),len(q))
A=pd.read_csv('gainA_emulated.csv'); A=A[A.q=='q60']; print(A.groupby(['view','Vd']).apply(lambda z:pd.Series(dict(zip(('raw','n'),(10*np.polyfit(z.Vm[z.Vm.between(510,570)],z.lng[z.Vm.between(510,570)],1)[0],len(z))))),include_groups=False)); G=pd.read_csv('gain76_emulated.csv'); print(G.round(3).to_string()); print('doubling V',(10*np.log(2)/np.array([.32,.34,.35,.36])).round(1))
print(pd.read_csv('recov.csv').head(3).to_string())
print('==== memory slope weighted as in the fits, by drift voltage; recovery order')
for ch in 'ACD':
    for Vd,z in T[(T.run=='run_76')&(T.ch==ch)&(T['view']=='x')&(T.Vm<=555)].groupby('Vd'):
        z=z[z.lng.notna()]
        if z.Vm.nunique()<3: continue
        s=z.groupby('Vm').agg(l=('lng','mean'),k=('lng','size')); print(ch,Vd,'false slope %.4f per 10 V'%np.polyfit(s.index/10,s.l,1,w=np.sqrt(s.k))[0],s.l.round(3).to_dict())
R=pd.read_csv('recov.csv'); R['g']=R.run.map(S); print(R[(R.cls=='ded')&R.g.notna()&(R.ch!='B')&~((R.g=='161')&(R.ch!='A'))].pivot_table(index=['g','ch','view'],columns='Vm',values='T50',aggfunc='median').round(1).to_string())
