"""pairs.py -- second tracks of the capture part.  Rates per pulse of own-trigger events with exactly two good tracks (none point-like), minus random partners (tracks in triggers of B or D alone with arrival time > 240 ns, scaled to 600 ns as in second/d2.py, same class and time bin), minus 12B + constant (fit 34-74 ms).
f = (pair rate, captures) / (tracked rate, captures), for events in which any track points to the capsule (pt), others (off), all.  Second-track efficiency early: divided once more by eff(t). -> pairs_time.csv, paircap.csv; optional argv: qmin of the weaker track relative (f_min cut), tag"""
import sys; from rates import *
import os; KS=float(os.environ.get('KS','1')); LS=float(os.environ.get('LS','34')); FS=float(os.environ.get('FS','1'))
SEP=float(sys.argv[1]) if len(sys.argv)>1 else 0.; TAG=sys.argv[2] if len(sys.argv)>2 else ''
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','trig_A','trig_B','trig_C','trig_D','point_like','low_charge','q_total','hv_ok','t_arr_ns']); d=d[(d.arm!='D')&(d.intensity_e10>50)&(d.ms>6)]
D=pd.read_csv('den.csv'); E=np.r_[6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,31,34,37,40,45,50,55,60,65,70,74.]; WN=[(8,10),(10,12),(12,16),(16,20),(20,25),(8,12),(12,25),(8,25)]
X=lambda lo,hi:TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/(hi-lo); T=[];O=[]
for a in 'AC':
    g=d[d.arm==a]; o=g[g.trig_this_arm]; ow=o.ms.between(40,74); c0=np.median((o.x_local-ZM*o.tanx)[ow]); c1=np.median((o.y_local-ZM*o.tany)[ow]); sil=g[~g.trig_A&~g.trig_C&~g.point_like&(g.trig_B|g.trig_D)&(g.t_arr_ns>240)]; sil=sil.assign(wt=np.where(sil.t_arr_ns<480,2.5,1.))
    o=o.assign(ev=o.groupby(['tag','event_id'],sort=False).ngroup()).sort_values(['ev','q_total'],ascending=[True,False]); n=o.groupby('ev').ev.transform('size'); npl=o.groupby('ev').point_like.transform('sum'); o['px']=o.x_local-ZM*o.tanx-c0
    o['pt']=(o.px.abs()<40)&~o.point_like; o['pt']=o.groupby('ev').pt.transform('any'); s=o[~o.point_like].drop_duplicates('ev'); sil['pt']=(sil.x_local-ZM*sil.tanx-c0).abs()<40; q=o[(n==2)&(npl==0)]; i,j=q.iloc[::2].reset_index(drop=True),q.iloc[1::2].reset_index(drop=True); i['sep']=np.maximum(abs(i.x_local-j.x_local),abs(i.y_local-j.y_local)); i=i[i.sep>=SEP]
    for h,sel in (('all',lambda r:r.nrun>0),('even',lambda r:r.nrun%2==0),('odd',lambda r:r.nrun%2==1)):
        H={}
        for cl in ('ded','par'):
            z=D[(D.arm==a)&(D.cls==cl)&((D.odd==1) if h=='odd' else (D.odd==0) if h=='even' else D.odd>=0)]; P=z.drop_duplicates('odd').protons.sum()/7e12; ns=np.histogram((z.lo+z.hi)/2,E,weights=z.silent)[0]; dt=np.diff(E)
            C=lambda r:r[((r.intensity_e10>=600)==(cl=='ded'))&sel(r)]
            f=lambda r,p:(lambda r,w:(np.histogram(r.ms,E,weights=w)[0]/P/dt,np.histogram(r.ms,E,weights=w*w)[0]/P**2/dt**2,np.histogram(r.ms,E)[0]))(r,1/live(cl,r.ms.to_numpy())[0]/eff(a,cl,r.ms.to_numpy())[0]**p)
            rs=np.histogram(C(sil).ms,E,weights=C(sil).wt)[0]; rnd=rs/np.maximum(ns,1); ef=eff(a,cl,(E[1:]+E[:-1])/2)[0]
            S_,I_=C(s),C(i); z_=C(sil); rp=np.histogram(z_.ms[z_.pt],E,weights=z_.wt[z_.pt])[0]/np.maximum(rs,1); ra=f(S_,1)[0]; pp=f(S_[S_.pt],1)[0]/ra; anyp=pp+(1-pp)*rp
            for k,m1,m2 in (('pt',S_.pt,I_.pt),('off',~S_.pt,~I_.pt),('all',S_.ms>0,I_.ms>0)):
                r1,v1,n1=f(S_[m1],1); r2,v2,n2=f(I_[m2],2); keep=KS*{'A':.83,'C':.74}[a]*(1 if SEP==0 else 1-(SEP/200)**2/2); rr=ra*rnd*keep/ef*dict(pt=anyp,off=1-anyp,all=1.)[k]; H[cl,k]=(r1,v1,r2,v2,rr,P); 
                for b in range(len(dt)): T.append(dict(arm=a,half=h,cls=cl,sel=k,lo=E[b],hi=E[b+1],n1=n1[b],n2=n2[b],r1=r1[b],r2=r2[b],rand=rr[b],f=r2[b]/r1[b],frand=rnd[b]*keep))
        for k in ('pt','off','all'):
            for cl in ('ded','par','both'):
                cs=['ded','par'] if cl=='both' else [cl]; W=sum(H[c,k][5] for c in cs); r1,v1,r2,v2,rr=[sum(H[c,k][m]*(H[c,k][5]/W)**(2 if m in(1,3) else 1) for c in cs) for m in range(5)]; y2=r2-rr; v2=v2+(.05*rr)**2; lt=E[:-1]>=LS; xb=X(E[:-1],E[1:]); A=np.c_[xb,np.ones(len(xb))]
                def fit(y,v): w=1/v[lt]; Ci=np.linalg.inv((A[lt].T*w)@A[lt]); return Ci@(A[lt].T*w)@y[lt],Ci
                p1,C1=fit(r1,v1)
                # late pairs: same 12B/constant mixture -> constant pair fraction fb
                w=r1[lt]**2/v2[lt]; fb=(y2[lt]/r1[lt]*w).sum()/w.sum(); efb=w.sum()**-.5
                for lo,hi in WN:
                    u=(E[:-1]>=lo)&(E[1:]<=hi); dt=np.diff(E)[u]; B=A[u]; m1=(B*dt[:,None]).sum(0); late=FS*(m1@p1); el=(m1@C1@m1)**.5; R1=(r1[u]*dt).sum(); V1=(v1[u]*dt**2).sum(); R2=(y2[u]*dt).sum(); V2=(v2[u]*dt**2).sum(); c1_=R1-late; c2=R2-fb*late; f_=c2/c1_; e=np.sqrt(V2+(efb*late)**2+(fb*el)**2+f_**2*(V1+el**2))/c1_
                    O.append(dict(arm=a,half=h,cls=cl,sel=k,lo=lo,hi=hi,cap=c1_,ecap=np.hypot(V1**.5,el),share=c1_/R1,paircap=c2,fcap=100*f_,err=100*e,fb=100*fb,efb=100*efb,rand=100*(rr[u]*dt).sum()/R1,raw=100*(r2[u]*dt).sum()/R1))
pd.DataFrame(T).to_csv(f'pairs_time{TAG}.csv',index=False); O=pd.DataFrame(O); O.to_csv(f'paircap{TAG}.csv',index=False); pd.set_option('display.width',220); print(O[(O.half=='all')&(O.cls=='both')].round(3).to_string()); q=O[(O.lo.isin([8,12]))&(O.hi.isin([12,25]))&(O.sel=='pt')]; print(q.pivot_table(index=['arm','lo','hi','half'],columns='cls',values=['fcap','err']).round(2).to_string())
