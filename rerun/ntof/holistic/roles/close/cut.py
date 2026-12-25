"""cut.py -- late second tracks with the point-like legs taken out (f >= T in either leg), data and simulation alike. POST HOC.
data = pairs - random tracks (silent arms, per class) - beam-off pairs; simulation = digi's frozen count x its response x 1.03.  -> cut_ratio.csv, cut_separation.csv"""
import numpy as np,pandas as pd; O='/media/ucla/work/ntof_pass2/holistic/close/'; H=O+'../'
ON=pd.read_csv(H+'pairs/r2/own_n.csv'); F=pd.read_csv(H+'digi/final.csv').set_index('arm'); Q=pd.read_csv(H+'digi/bench_eff.csv'); RN=pd.read_csv(H+'pairs/r2/rand_n.csv')
B=pd.read_parquet(O+'pairb_beam.parquet'); C=pd.read_parquet(O+'pairb_cosmic.parquet'); D=pd.read_parquet(O+'pairb_digi.parquet'); R=pd.read_parquet(O+'randleg.parquet'); S1=pd.read_parquet(O+'leg_single.parquet').merge(pd.read_parquet(O+'ev_single.parquet')[['tag','arm','event_id','track_id','x_local','y_local']],on=['tag','arm','event_id','track_id'])
COS={'A':17.,'C':15.}; BB=np.array([0,12,24,40,80,120,200,400]); E=np.array([0,12,24,40,60,80,100,120,150,180,220,260,320]); rng=np.random.default_rng(5)
def nT(a): return ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum()
def randrate(a,T):          # non-blob random tracks per 1e5 tracked events, formula of pairs/r2/fit.py; blob tracks counted as they are
    n=RN[(RN.K==a)&RN.trg.isin(['B','D'])].n.sum(); r=R[(R.arm==a)]; g=r[r.f<T]; k=g.tb.between(200,480).sum(); hi=g.tb.between(480,700).sum(); return 1e5*(k/280*600+hi)/n,1e5*np.hypot(k**.5/280*600,hi**.5)/n,1e5*(r.f>=T).sum()/n,g
def one(a,T,dtm=None):
    N=nT(a); b=B[B.arm==a]; c=C[C.arm==a]; d=D[D.arm==a]; kb,kc,kd=(q.fm<T for q in (b,c,d)); rr,er,rb,g=randrate(a,T); s1=S1[(S1.arm==a)&(S1.f<T)][['x_local','y_local']].to_numpy(); r1=g[['x_local','y_local']].to_numpy(); hr=np.histogram(abs(r1[rng.integers(len(r1),size=200000)]-s1[rng.integers(len(s1),size=200000)]).max(1),E)[0]/2e5*rr
    n=kb.sum(); fc=kc.mean(); data=n/N*1e5-rr-COS[a]*fc; e=np.sqrt(n)/N*1e5; h=np.histogram(b.s[kb],E)[0]; hc=np.histogram(c.s[kc],E)[0]/len(c)*COS[a]
    q=Q[(Q.arm==a)&(Q.scale==1)]; q=(q[q.src=='real'].eff.values/q[q.src=='digi'].eff.values); q[0]=1; bc=np.digitize((E[1:]+E[:-1])/2,BB)-1; sim=d.wt[kd].sum(); m=np.histogram(d.s,E,weights=d.wt)[0]; nrm=F.response[a]/((m*q[bc]).sum()/m.sum()); mk=np.histogram(d.s[kd],E,weights=d.wt[kd])[0]; m2=np.histogram(d.s[kd],E,weights=d.wt[kd]**2)[0]; ex=mk*q[bc]*nrm*1.03; exp=ex.sum()+0*sim
    rel=np.sqrt((e/data)**2+(20*(rr/(135 if a=='A' else 84))/data)**2+(d.wt[kd]**2).sum()/sim**2+F.rel_response[a]**2+F.rel_edges[a]**2+F.rel_plastic_born[a]**2)
    return dict(arm=a,T=T,N=N,pairs=n/N*1e5,random=rr,random_err=er,random_blob=rb,cosmic=COS[a]*fc,data=data,data_err=e,sim_kept=sim/d.wt.sum(),muon_kept=fc,expected=exp,ratio=data/exp,err=data/exp*rel),pd.DataFrame(dict(arm=a,T=T,lo=E[:-1],hi=E[1:],data=h/N*1e5-hr-hc,data_err=np.sqrt(h)/N*1e5,random=hr,expected=ex,expected_err=ex*np.sqrt(m2/np.maximum(mk,1e-9)**2+F.rel_response[a]**2+.03**2)))
if __name__=='__main__':
    X=[];Y=[]
    for T in (9,.9,.85,.8):
        for a in 'AC': x,y=one(a,T); X.append(x); Y.append(y)
    X=pd.DataFrame(X); print(X.round(3).to_string()); X.to_csv(O+'cut_ratio.csv',index=False); Y=pd.concat(Y); Y.to_csv(O+'cut_separation.csv',index=False)
    for a in 'AC':
        for T in (9,.85): y=Y[(Y.arm==a)&(Y['T']==T)]; print(a,T); print(y.assign(r=y.data/y.expected,er=np.hypot(y.data_err/y.data,y.expected_err/y.expected)*abs(y.data/y.expected)).drop(columns=['arm','T']).round(1 if 0 else 2).to_string())
