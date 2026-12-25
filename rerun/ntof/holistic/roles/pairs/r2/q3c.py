"""r2/q3c.py -- final capture prediction: strata at the final edges x response per stratum and separation (12B digitised, all cuts), library alone and with the external source; share of the external source from the absolute tracked capture yield.  Same machinery on 12B as closure."""
from q3 import *; import warnings; warnings.filterwarnings('ignore')
RS=pd.read_csv(H+'r2/q3_response.csv').query("sample=='12B'"); X=pd.read_parquet(H+'cache/sim_tracks.parquet'); X=X[X.dist<10]
S=pd.read_parquet(W/'g4lib2/b12_digi/steps.parquet',columns=['eventID','armID','file','kind']).drop_duplicates(); S['eid']=(S.file.str[-3:].astype(int)*10**6+S.eventID)*4+S.armID
L,_=G.load(W/'g4lib2/parts_lib'); q=prep(L); q['src']=np.where(q.cap.astype(str).str.contains('elsewhere'),'elsewhere','capsule'); b=prep(pd.concat([pd.read_parquet(f) for f in sorted((W/"g4lib2/parts_b12").glob('*.parquet'))]))
def seps(Q,f):
    x=Q[Q.ins].set_index(['file','event','arm']); x=x.loc[x.index.isin(f.index[f.kind=='pair'])]; g=x.groupby(level=[0,1,2]); r=g.agg(u0=('um','min'),u1=('um','max'),v0=('vm','min'),v1=('vm','max')); return np.maximum(r.u1-r.u0,r.v1-r.v0)
# separation-dependent response of the 'pair' stratum
f0=b.groupby(['file','event','arm']).agg(k=('ins','sum'),P=('plas_bar_eV','max'),Wl=('wall_bar_eV','max')); f0=f0[(f0.k>=2)&(f0.P>=3.2e6)&(f0.Wl>=.285e6)]; f0['kind']='pair'; sp=seps(b,f0).reset_index(); sp.columns=['file','event','arm','sep']; sp['eid']=(sp.file.astype(str).str[-3:].astype(int)*10**6+sp.event)*4+sp.arm; sp=sp.set_index('eid').sep
P2={}
for a in 'AC':
    k=S[S.kind=='pair']; se=np.digitize(sp.reindex(k.eid).to_numpy(),SE)-1; m=X[(X.arm==a)&(X.file=='pair')].groupby('eventID').match.nunique().reindex(k.eid).fillna(0).to_numpy(); P2[a]=[(int((se==i).sum()),int(((se==i)&(m>=2)).sum())) for i in range(4)]; print(a,'pair stratum: N, two by separation',SE.tolist(),P2[a],'unmatched sep',np.isnan(sp.reindex(k.eid)).sum())
p=lambda a,k,c:(lambda r:(r[c],r.N))(RS[(RS.arm==a)&(RS.kind==k)].iloc[0]); lone2=(2,8000); REAL={'A':(.96,.07),'C':(.84,.06)}; B=lambda k,n:rng.beta(k+.5,n-k+.5)
def pred(Q,a,nt=300,edge=True,**kw):
    out=[]; F={}
    for t in range(nt):
        s=t%30 if edge else 0
        if s not in F: f=strata(Q,a,**(dict(seed=s) if edge else kw)); v=f.kind.value_counts(); h=np.histogram(seps(Q,f),SE)[0]; F[s]=(len(f),v.get('lone',0),v.get('near',0),h)
        n,l,nr,h=F[s]; h=rng.poisson(h); l1,n1,p1=(B(*p(a,k,'one')) for k in('lone','near','pair')); num=sum(h[i]*B(P2[a][i][1],P2[a][i][0]) for i in range(4))+nr*B(*p(a,'near','two')[:1],p(a,'near','two')[1])+l*rng.beta(lone2[0],lone2[1]); out.append(100*num/(l*l1+nr*n1+h.sum()*p1))
    return np.mean(out),np.std(out),np.mean([x[0] for x in F.values()])
O=[]
for a in 'AC':
    for nm,Q in (('captures, library',q),('  capsule only',q[q.src=='capsule']),('  elsewhere only',q[q.src=='elsewhere']),('12B capsule (closure)',b)):
        if nm[:3]=='12B': m,e,n=pred(b,a,60,edge=False)
        else: m,e,n=pred(Q,a)
        O.append(dict(arm=a,source=nm,tracked=n,pred=m,err=e,with_real=m*REAL[a][0],with_real_err=m*REAL[a][0]*np.hypot(e/m,REAL[a][1]/REAL[a][0]))); print(O[-1],flush=True)
pd.DataFrame(O).to_csv(H+'r2/q3_prediction.csv',index=False)
# absolute tracked capture yield, 8-25 ms
T=pd.read_parquet(H+'cache/ev_beam.parquet'); Lt=pd.read_csv(W/'holistic/trigger/livetime.csv'); Lt=Lt[(Lt.lo>=5)]; liv=Lt.groupby(['lo','hi']).live_ms.sum(); e=np.r_[[x[0] for x in liv.index],74.]; mid=(e[1:]+e[:-1])/2; wd=np.diff(e)
for a in 'AC':
    n=np.histogram(T.ms[T.arm==a],e)[0]; r=n/liv.to_numpy(); m=e[:-1]>=25; A=np.c_[np.exp(-mid/29.14),np.ones(len(mid))]; c=np.linalg.lstsq(A[m]/r[m,None]*np.sqrt(n[m])[:,None],np.sqrt(n[m]),rcond=None)[0]; exc=(r-A@c)*wd*277337/256825; k=(e[:-1]>=8)&(e[1:]<=25)
    f=strata(q[q.arm.isin([0,1,2,3])],a).reset_index(); E=q.groupby(['file','event']).neutron_E_eV.first(); t=19.5*np.sqrt(5.2270e-9/E.reindex(pd.MultiIndex.from_frame(f[['file','event']])).to_numpy())*1e3; w=5.33e6/5e9/4; r1=p(a,'lone','one')[0]/p(a,'lone','one')[1]
    for lo,hi in ((5,8),(8,12),(12,25)): kk=(e[:-1]>=lo)&(e[1:]<=hi); print(a,lo,hi,'tracked non-12B per pulse data %.3f'%exc[kk].sum(),'library x eff %.3f +- %.3f'%(((t>=lo)&(t<hi)).sum()*w*r1,((t>=lo)&(t<hi)).sum()**.5*w*r1),'12B+cos %.3f'%(((A@c)*wd)[kk].sum()))
