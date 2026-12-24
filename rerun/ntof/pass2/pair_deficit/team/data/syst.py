"""syst.py -- capture-pair fraction: scan of what sets the capture share (tau, cosmic rate, early efficiency loss); [from inten3.py:  -- inten2 with ONE capture share per time bin for all intensity classes, from the unselected sample (no regression-to-the-mean bias); variants of dead-time cut, 12B norm window, fit start; + split bunches check"""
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
    a1=np.histogram(t.ms,E)[0]; R0=X0/L0
    for lab,tau,cosm,loss in (('nominal',29.14,.025,0),('tau 28.6',28.6,.025,0),('tau 29.9',29.9,.025,0),('cosmics 15 Hz',29.14,.015,0),('cosmics 35 Hz',29.14,.035,0),('eff -5% at 12 ms',29.14,.025,.05),('eff -10% at 12 ms',29.14,.025,.10),('eff -20% at 12 ms',29.14,.025,.20)):
        bv=np.array([tau*(np.exp(-(p-25)/tau)-np.exp(-(q-25)/tau))/(q-p) for p,q in zip(E[:-1],E[1:])]); late=E[:-1]>=40
        yb=a1[late].sum()/T0[late].sum(); B=((R0-cosm)[late]*L0[late]).sum()/(bv[late]*L0[late]).sum(); ef=1-loss*np.exp(-(mid-12.5)/8.); xc=1-yb*ef*(B*bv+cosm)/(R0*a1/T0); xc[E[:-1]>=35]=0
        X=[]
        for c in range(K):
            g=t[cl==c]; n1=np.histogram(g.ms,E)[0]; n2=np.histogram(g.ms[g.n>=2],E)[0]; Rt=R[c]*n1/NT[c]
            for i in range(NB): X.append(dict(lo=E[i],Rt=Rt[i],n1=n1[i],n2=n2[i],xc=xc[i]))
        x=pd.DataFrame(X); x=x[x.lo>=14]; x['f']=100*x.n2/x.n1; x['fe']=100*np.sqrt(np.maximum(x.n2,1))/x.n1
        M=np.c_[1-x.xc,x.xc,x.Rt]; W=(1/x.fe**2).to_numpy(); V=np.linalg.inv(M.T@(M*W[:,None])); b=V@M.T@(W*x.f); chi=(((x.f-M@b)**2)*W).sum(); s=np.sqrt(np.diag(V))
        res.append(dict(arm=a,var=lab,xc14=xc[2],xc27=xc[E[:-1]==25][0],f_beta=b[0],eb=s[0],f_cap=b[1],ec=s[1],k=b[2],chi2=chi,ndf=len(x)-3))
T=pd.DataFrame(res); T.to_csv('syst.csv',index=False); print(T.round(3).to_string())
# run dependence of the late fraction (>=25 ms), accidentals taken with k*Rt neglected (raw fraction)
for a in 'AC':
    t=pd.read_parquet(f'g{a}.parquet',columns=['run','subrun','ev','ms','n']).drop_duplicates('ev'); t=t[t.ms>=25]; g=t.groupby('run',observed=True).agg(n1=('n','size'),n2=('n',lambda x:(x>=2).sum())); g=g[g.n1>2000]; p=g.n2.sum()/g.n1.sum(); z=(g.n2-p*g.n1)/np.sqrt(p*g.n1); print(a,'runs',len(g),'chi2',round((z**2).sum(),1),'late raw fraction',round(100*p,3)); print('  outliers',{k:(round(100*g.n2[k]/g.n1[k],2),round(z[k],1)) for k in z.index if abs(z[k])>3}); h=len(g)//3; print('  thirds of the campaign %',[round(100*g.n2.iloc[i*h:(i+1)*h].sum()/g.n1.iloc[i*h:(i+1)*h].sum(),3) for i in range(3)])
