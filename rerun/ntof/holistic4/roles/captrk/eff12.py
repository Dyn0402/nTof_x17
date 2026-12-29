"""eff12.py -- early tracking efficiency of A and C from 12B electrons above the end of the 27Al captures.  Own-trigger tracks, |px| < 40 mm minus .75 x (60-120 mm), plastic energy > E0 (tube law: response/curves.csv, per bar; or the old curve).
R(t) = rate/live / (12B + constant fitted at 34-74 ms) = efficiency relative to late.  Capture leak from Geant4 (simtrk.parquet + sim/al_*_arms, same smearing) x capsule tracks of peak.csv.  -> eff12.csv (bins), eff12_fac.csv (factor on the r5 table)"""
from rates import *; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry'); import scint_cal as S,glob
E=np.r_[3,4,5,6,8,10,12,14,16,20,25,34,40,47,55,64,74.]; NB=11; XT=(np.exp(-E[:-1]/TAU)-np.exp(-E[1:]/TAU))*TAU; DT=np.diff(E); CU=pd.read_csv('../response/curves.csv').query("per=='prod'"); TR=pd.read_csv('../response/trk12b.csv').query('half==2').set_index('bar')
def en(mv,bar,law):
    if law=='old': return S.plastic_MeV(mv,bar)[0]
    c=CU[CU.bar==bar]; e,m=np.r_[0,c.E],np.r_[0,c.mV]; return np.where(mv<m[-1],np.interp(mv,m,e),e[-1]+(mv-m[-1])/(m[-1]-m[-2])*(e[-1]-e[-2]))
def data(law):
    d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total','plastic_mv_this_arm','t_arr_ns']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&d.ms.between(3,74)]; L=[]
    for a in 'AC':
        g=d[d.arm==a]; px=g.x_local-ZM*g.tanx; g=g.assign(px=(px-np.median(px[g.ms>40])).abs()).sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); b2=(g.x_local+150*g.tanx>0).to_numpy(); mv=g.plastic_mv_this_arm.to_numpy(float); g['En']=np.where(b2,en(mv,a+'2',law),en(mv,a+'1',law)); L.append(g[(g.En>4)&(g.px<120)])
    d=pd.concat(L); d['ded']=d.intensity_e10>=600; t=d.ms.to_numpy(); d['w']=np.where(d.ded,1/live('ded',t)[0],1/live('par',t)[0]); d['sb']=np.where(d.px<40,1.,np.where(d.px>60,-SB,0.)); return d
SB=2/3.
def leak():      # share of tracked capsule captures with a smeared pulse above E0
    A=pd.concat([pd.read_parquet(f,columns=['event','arm','pL','pR']).assign(job=f[:-13]) for f in glob.glob('sim/al_*_arms.parquet')]); t=pd.read_parquet('simtrk.parquet',columns=['event','arm','job','seed']).drop_duplicates(['event','arm','job','seed']).merge(A,on=['event','arm','job']); r=np.random.default_rng(4); O={}
    for a,i in (('A',2),('C',3)):
        q=t[t.arm==i]; e=np.zeros(len(q))
        for c,b in (('pL',a+'1'),('pR',a+'2')): x=q[c].to_numpy(float); s=S._pearson(x,r.normal(size=len(x)),TR.a[b],TR.b[b]); e=np.maximum(e,np.where(x>0,s,0))
        O[a]=e
    return O
def look(q,E0,g=1.):      # q: rows of one arm and class (or half); returns ratio, error, n per bin
    m=(q.En*g>E0).to_numpy(); t,w=q.ms.to_numpy()[m],(q.w*q.sb).to_numpy()[m]; y=np.histogram(t,E,weights=w)[0]; v=np.histogram(t,E,weights=w*w)[0]+1e-9; u=E[:-1]>=34; A=np.c_[XT,DT]; C=np.linalg.inv((A[u].T/v[u])@A[u]); p=C@(A[u].T/v[u])@y[u]; F=A@p; eF=np.sqrt(((A@C)*A).sum(1)); return y,v,F,eF,np.histogram(t[w>0],E)[0]
if __name__=='__main__':
    pd.set_option('display.width',220); LK=leak(); PK=pd.read_csv('peak.csv'); DN=pd.read_csv('den.csv'); O=[]
    print('leak share above 6 7 7.5 8 9 10 MeV:',{a:[round(float((LK[a]>z).mean()),5) for z in (6,7,7.5,8,9,10)] for a in LK})
    for law in ('tube','old'):
        d=data(law)
        for a in 'AC':
            for cl in ('par','ded'):
                P=DN[(DN.arm==a)&(DN.cls==cl)].drop_duplicates('odd').protons.sum()/7e12
                for h in ('all','even','odd'):
                    q=d[(d.arm==a)&(d.ded==(cl=='ded'))]; q=q if h=='all' else q[q.nrun%2==(h=='odd')]
                    for E0 in (7,7.5,8,8.5,9,10):
                        y,v,F,eF,n=look(q,E0); yg=look(q,E0,1.01); S1=(yg[0]/yg[2])/(y/F)-1
                        for i in range(NB):
                            k=PK[(PK.arm==a)&(PK.cls==cl)&(PK.lo>=E[i])&(PK.hi<=E[i+1])]; te=np.average(eff(a,cl,np.linspace(E[i],E[i+1],21)[:-1]+.01)[0]); lk=(k.caps.sum()*P*te*(LK[a]>E0).mean()*.95 if len(k) and h=='all' else (k.caps.sum()*P*te*(LK[a]>E0).mean()*.95*n[i]/max(1,look(d[(d.arm==a)&(d.ded==(cl=='ded'))],E0)[4][i]) if len(k) else 0)); O.append(dict(law=law,arm=a,cls=cl,half=h,E0=E0,lo=E[i],hi=E[i+1],n=n[i],R=(y[i]-lk)/F[i],err=np.hypot(v[i]**.5/F[i],y[i]*eF[i]/F[i]**2),leak=lk/F[i],table=te,per_gain=S1[i]))
    O=pd.DataFrame(O); O['fac']=O.R/O.table; O['efac']=O.err/O.table; O.to_csv('eff12.csv',index=False)
    z=O[(O.half=='all')&(O.E0==8)]; print(z.assign(s=[f'{r:.3f}+-{e:.3f} ({t:.2f}) n{n} l{l:.3f}' for r,e,t,n,l in zip(z.R,z.err,z.table,z.n,z.leak)]).pivot(index=['law','lo'],columns=['arm','cls'],values='s').to_string()); R=[]
    for (law,h,E0),q in O.groupby(['law','half','E0']):
        for nm,lo,hi in (('5-12',5,12),('5-8',5,8),('8-12',8,12),('12-20',12,20),('20-34',20,34)):
            for who,s in (('all',q),('A',q[q.arm=='A']),('C',q[q.arm=='C']),('par',q[q.cls=='par']),('ded',q[q.cls=='ded'])):
                s=s[(s.lo>=lo)&(s.hi<=hi)&(s.table>.3)]; w=1/(s.efac**2); m=(s.fac*w).sum()/w.sum(); R.append(dict(law=law,half=h,E0=E0,win=nm,who=who,n=s.n.sum(),fac=m,err=w.sum()**-.5,chi2=(((s.fac-m)/s.efac)**2).sum(),ndf=len(s)-1))
    R=pd.DataFrame(R); R.to_csv('eff12_fac.csv',index=False); z=R[R.half=='all']; print(z.assign(s=[f'{r:.3f}+-{e:.3f}' for r,e in zip(z.fac,z.err)]).pivot(index=['law','win','who'],columns='E0',values='s').to_string()); print(R[(R.law=='tube')&(R.E0==8)&(R.who=='all')].round(3).to_string())
