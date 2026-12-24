"""inten3.py -- inten2 with ONE capture share per time bin for all intensity classes, from the unselected sample (no regression-to-the-mean bias); variants of dead-time cut, 12B norm window, fit start; + split bunches check"""
from lib import *; import glob,re
E=np.array([12,13,14,15,16,18,20,22.5,25,30,35,40,50,60,74.]); mid=.5*(E[1:]+E[:-1]); NB=len(mid)
bav=np.array([29.14*(np.exp(-(a-25)/29.14)-np.exp(-(b-25)/29.14))/(b-a) for a,b in zip(E[:-1],E[1:])])
cut=[4,9,13,17,21,60]; K=len(cut)-1; keys={}; LV=np.zeros((K,NB)); NX=np.zeros((K,NB)); NT=np.zeros((K,NB)); L0=np.zeros(NB); X0=np.zeros(NB); T0=np.zeros(NB)
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_run_*.parquet')):
    m=re.search(r'trigtime_(run_\d+)_(.*)\.parquet',f)
    if m[1] in PRE: continue
    d=pd.read_parquet(f)
    if not len(d): continue
    q=d[d.bunch>0][['eventId','bunch','t_dream_ns']].dropna(); q['ms']=q.t_dream_ns/1e6; q['nl']=(q.ms>40).groupby(q.bunch).transform('sum'); q=q.sort_values(['bunch','ms'],kind='stable'); nx=q.groupby('bunch').ms.shift(-1); nx=nx.where(nx<=74.9,np.inf).to_numpy(); q['cl']=pd.cut(q.nl,cut,labels=False)
    keys[(m[1],m[2])]=(q.eventId.to_numpy(np.int64),q.cl.fillna(-1).to_numpy(np.int8))
    s=q.ms.to_numpy()+.22; en=np.minimum(nx,74.9); ok=en>s; L0+=np.diff([(np.minimum(en[ok],x)-np.minimum(s[ok],x)).sum() for x in E]); X0+=np.histogram(nx[nx>s],E)[0]; T0+=np.histogram(q.ms,E)[0]
    for c in range(K):
        j=(q.cl==c).to_numpy(); s=q.ms.to_numpy()[j]+.22; en=np.minimum(nx[j],74.9); ok=en>s; LV[c]+=np.diff([(np.minimum(en[ok],x)-np.minimum(s[ok],x)).sum() for x in E]); y=nx[j]; NX[c]+=np.histogram(y[y>s],E)[0]; NT[c]+=np.histogram(q.ms[j],E)[0]
R=NX/LV; res=[]; ALL={}
G4={'A':2.24,'C':1.91}
for a in 'AC':
    t=pd.read_parquet(f'g{a}.parquet',columns=['run','subrun','event_id','ms','ev','n','chi2dof_x','dca_source_mm','wall_'+a,'plastic_'+a]); t['cmax']=t.groupby('ev').chi2dof_x.transform('max'); t=t.drop_duplicates('ev'); cl=np.full(len(t),-1,np.int8); rs=t.run.astype(str).to_numpy(); ss=t.subrun.astype(str).to_numpy(); eid=t.event_id.to_numpy()
    for (r,s),ix in t.reset_index(drop=True).groupby([rs,ss]).indices.items():
        if (r,s) in keys:
            k,c=keys[(r,s)]; mp=pd.Series(c,index=k); mp=mp[~mp.index.duplicated()]; cl[ix]=mp.reindex(eid[ix]).fillna(-1).to_numpy(np.int8)
    q8=t.chi2dof_x.quantile(.98); fired=(t['wall_'+a]&t['plastic_'+a]).to_numpy()
    for lab,sel,pq2 in (('all',np.ones(len(t),bool),1e9),('own arm fired',fired,1e9),('pair chi2 < 98 % of singles',np.ones(len(t),bool),q8)):
      for nlab,nlo in (('norm 35-74',35),('norm 40-74',40),('norm 50-74',50)):
        a1=np.histogram(t.ms[sel],E)[0]; late=E[:-1]>=nlo; R0=X0/L0; yb=a1[late].sum()/T0[late].sum(); B=((R0-.025)[late]*L0[late]).sum()/(bav[late]*L0[late]).sum(); xall=1-yb*(B*bav+.025)/(R0*a1/T0); xall[E[:-1]>=35]=0
        X=[]
        for c in range(K):
            g=t[(cl==c)&sel]; n1=np.histogram(g.ms,E)[0]; n2=np.histogram(g.ms[(g.n>=2)&(g.cmax<pq2)],E)[0]; y=n1/NT[c]; Rt=R[c]*y
            xc=xall
            for i in range(NB): X.append(dict(cl=c,lo=E[i],Rt=Rt[i],n1=n1[i],n2=n2[i],xc=xc[i]))
        X=pd.DataFrame(X); X['f']=100*X.n2/X.n1; X['fe']=100*np.sqrt(np.maximum(X.n2,1))/X.n1
        xm=X.groupby('lo').apply(lambda g:np.average(g.xc,weights=g.n1),include_groups=False)
        if lab=='all' and nlo==40: print(a,'capture share of tracked singles',xm.round(3).to_dict()); print('   per class at 12 ms',X[X.lo==12].xc.round(3).tolist())
        for lo in (12,14,16):
            x=X[X.lo>=lo]; M=np.c_[1-x.xc,x.xc,x.Rt]; W=(1/x.fe**2).to_numpy(); V=np.linalg.inv(M.T@(M*W[:,None])); b=V@M.T@(W*x.f); chi=(((x.f-M@b)**2)*W).sum(); s=np.sqrt(np.diag(V)); L=X[X.lo>=25]
            res.append(dict(arm=a,sel=lab,norm=nlab,lo=lo,f_beta=b[0],eb=s[0],f_cap=b[1],ec=s[1],k=b[2],ek=s[2],chi2=chi,ndf=len(x)-3,cap_share_late=np.average(L.xc,weights=L.n1)))
T=pd.DataFrame(res); T.to_csv('inten3.csv',index=False); print(T.round(3).to_string())
