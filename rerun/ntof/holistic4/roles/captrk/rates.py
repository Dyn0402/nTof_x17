"""rates.py -- rate of tracked own-trigger events of A and C against time since the flash, per nominal pulse (7e12 protons), corrected for dead time (r4/cal live_fraction, runs 82-162) and early efficiency (r5/cal).
Late fit 34-74 ms: 12B (tau 29.14 ms fixed) + constant; captures = the rest. Three classes: pt (|dx| < 40 mm at the capsule plane), off, all.  -> rates.csv, latefit.csv"""
import sys,numpy as np,pandas as pd; from pathlib import Path; RP=Path('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2'); ZM=239.6; TAU=29.14
LF=pd.read_csv(RP/'r4/cal/live_fraction.csv'); LF=LF[LF.runs=='82-162']; EF=pd.read_csv(RP/'r5/cal/early_efficiency.csv')
def live(c,t): q=LF[LF.cls==c]; return q.live_fraction.to_numpy()[np.clip(np.searchsorted(q.lo_ms.to_numpy(),t,'right')-1,0,len(q)-1)],q.rel_err.to_numpy()[np.clip(np.searchsorted(q.lo_ms.to_numpy(),t,'right')-1,0,len(q)-1)]
import os; EFAC=float(os.environ.get('EFAC','1'))      # factor on the early efficiency table before 9 ms, fading to 1 at 14 ms (eff12g.py); 1 = r5 table
def eff(a,c,t):
    q=EF[(EF.arm==a)&(EF.cls==c)]; i=np.searchsorted(q.lo.to_numpy(),t,'right')-1; ok=(i>=0)&(t<q.hi.max()); i=np.clip(i,0,len(q)-1); fa=1+(EFAC-1)*np.clip((14-np.asarray(t,float))/5,0,1); return np.where(ok,q.eff.to_numpy()[i],1.)*fa,np.where(ok,q.err.to_numpy()[i],0.)
def events(cols=()):
    d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','hv_ok','in_bunch','has_beam',*cols]) if True else 0
    return d
if __name__=='__main__':
    d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','hv_ok']); d=d[(d.arm!='D')&d.trig_this_arm&~d.point_like&(d.intensity_e10>50)]
    D=pd.read_csv('den.csv'); E=np.r_[3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,31,34,37,40,45,50,55,60,65,70,74.]; R=[];L=[]
    for a in 'AC':
        g=d[d.arm==a].copy(); ow=g.ms.between(40,74); c0=np.median((g.x_local-ZM*g.tanx)[ow]); c1=np.median((g.y_local-ZM*g.tany)[ow]); g['px']=g.x_local-ZM*g.tanx-c0; g['py']=g.y_local-ZM*g.tany-c1
        g=g.sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); g['pt']=g.px.abs()<40; print(a,c0,c1,len(g))
        for cl in ('ded','par'):
            q=g[(g.intensity_e10>=600)==(cl=='ded')]; lf,le=live(cl,q.ms.to_numpy()); ef,ee=eff(a,cl,q.ms.to_numpy()); w=1/lf/ef; b=np.digitize(q.ms,E)-1
            for h,mm in (('all',q.nrun>0),('even',q.nrun%2==0),('odd',q.nrun%2==1)):
                z=D[(D.arm==a)&(D.cls==cl)&((D.odd==1) if h=='odd' else (D.odd==0) if h=='even' else D.odd>=0)]; P=z.drop_duplicates('odd').protons.sum()/7e12
                for s,m in (('pt',q.pt),('off',~q.pt),('all',q.pt|~q.pt)):
                    for k in range(len(E)-1):
                        u=(b==k)&mm.to_numpy()&m.to_numpy(); dt=E[k+1]-E[k]; tm=(E[k]+E[k+1])/2; R.append(dict(arm=a,cls=cl,half=h,sel=s,lo=E[k],hi=E[k+1],n=u.sum(),rate=w[u].sum()/P/dt,err=(w[u]**2).sum()**.5/P/dt,sys=np.hypot(live(cl,np.array([tm]))[1][0],eff(a,cl,np.array([tm]))[1][0]/eff(a,cl,np.array([tm]))[0][0])))
    R=pd.DataFrame(R); X=lambda lo,hi:TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/(hi-lo); R['b']=0.
    for k,q in R.groupby(['arm','cls','half','sel']):
        z=q[q.lo>=34]; A=np.c_[X(z.lo,z.hi),np.ones(len(z))]/z.err.to_numpy()[:,None]; C=np.linalg.inv(A.T@A); p=C@A.T@(z.rate/z.err); chi=((z.rate/z.err-A@p)**2).sum(); xb=X(q.lo,q.hi).to_numpy(); m=xb*p[0]+p[1]; em=np.sqrt(C[0,0]*xb**2+2*C[0,1]*xb+C[1,1]); R.loc[q.index,'b']=xb*p[0]; R.loc[q.index,'c']=p[1]; R.loc[q.index,'late']=m; R.loc[q.index,'elate']=em; L.append(dict(zip(['arm','cls','half','sel'],k),b12=p[0],e=C[0,0]**.5,const=p[1],ec=C[1,1]**.5,chi2=chi,ndf=len(z)-2))
    R['cap']=R.rate-R.late; R['ecap']=np.hypot(R.err,R.elate); R['scap']=R.rate*R.sys; R['share']=R.cap/R.rate; R.to_csv('rates.csv',index=False); L=pd.DataFrame(L); L.to_csv('latefit.csv',index=False); pd.set_option('display.width',220); print(L.round(4).to_string())
    print(R[(R.half=='all')&(R.sel!='all')&(R.lo<40)].pivot_table(index=['lo','hi'],columns=['sel','arm','cls'],values='cap').round(4).to_string()); print(R[(R.half=='all')&(R.sel!='all')&(R.lo<40)].pivot_table(index=['lo','hi'],columns=['sel','arm','cls'],values='share').round(3).to_string())
