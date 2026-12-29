"""pairs4b.py -- claim 2, own code, bin by bin.  Own-trigger events of A and C; first track = in time (|t_arr|<200 ns); second track in time, separation > 24 mm.
Chance pairs from the side band 240-480 ns of the second track in the SAME triggers (x 400/240).  Every 1-4 ms bin: q = (pairs - chance)/tracks; capture pairs = sum w(n q - late x q_late), captures = sum w(n - late); w = 1/live/eff.  Option: second track divided by the early efficiency.
Expected: Geant4 capsule (simtrk) and frames x measured capsule share; second-track efficiency .895/.842. -> pairs4b.csv"""
import caps as K,numpy as np,pandas as pd
d=pd.read_parquet(K.C+'trk.parquet',columns=['tag','event_id','arm','x_local','y_local','ms','nrun','intensity_e10','trig_this_arm','point_like','t_arr_ns']); d=d[(d.arm!='D')&~d.point_like&d.trig_this_arm&(d.intensity_e10>50)&(d.ms>=6)&(d.ms<74)]
s=pd.read_parquet('../captrk/simtrk.parquet',columns=['arm','um','vm','seed','job','event','own_p']); b12=pd.read_parquet('../captrk/simb12.parquet',columns=['arm','um','vm','seed','job','event','own_p']); REC=dict(A=.895,C=.842); O=[]; SEP=24; E=np.r_[6,7,8,9,10,11,12,14,16,20,25,34,40,47,55,64,74.]; X=(np.exp(-E[:-1]/K.T)-np.exp(-E[1:]/K.T))*K.T; DT=np.diff(E); u=E[:-1]>=34; A_=np.c_[X,DT]
PK=pd.read_csv(K.C+'peak.csv').query("cls=='both'")
def sim(s,a):
    x=s[s.arm==dict(A=2,C=3)[a]].sort_values('own_p',ascending=False); g=x.groupby(['job','seed','event']); n=g.ngroups; f=x.assign(i=g.cumcount()); p=f[f.i==0].merge(f[f.i==1],on=['job','seed','event']); k=np.maximum(abs(p.um_x-p.um_y),abs(p.vm_x-p.vm_y))>SEP; return 100*k.sum()/n,100*k.sum()/n/p[k].drop_duplicates(['job','event']).shape[0]**.5
for a in 'AC':
    g=d[d.arm==a].sort_values('t_arr_ns',key=abs); g['i']=g.groupby(['tag','event_id'],sort=False).cumcount(); g['n']=g.groupby(['tag','event_id'],sort=False).i.transform('size'); f=g[(g.i==0)&(g.t_arr_ns.abs()<200)]; p=f[f.n==2].merge(g[g.i==1][['tag','event_id','x_local','y_local','t_arr_ns']],on=['tag','event_id'],suffixes=('','2')); p=p[np.maximum(abs(p.x_local-p.x_local2),abs(p.y_local-p.y_local2))>SEP]; g4,e4=sim(s,a); b4,eb=sim(b12,a); print(a,'Geant4 true pairs > 24 mm: capsule captures %.2f+-%.2f  12B %.2f+-%.2f'%(g4,e4,b4,eb))
    for h in('all','even','odd'):
        N=V=PR=VP=0; S=lambda q:q if h=='all' else q[(q.nrun%2)==(h=='odd')]
        for div in(0,1):
          N=np.zeros(len(DT));V=N.copy();PR=N.copy();VP=N.copy()
          for cl in('ded','par'):
            m=lambda q:(q.intensity_e10>=600)==(cl=='ded'); fs,ps=S(f[m(f)]),S(p[m(p)]); c=(E[1:]+E[:-1])/2; w=lambda t:1/K.look(K.LF[K.LF.cls==cl],'lo_ms','live_fraction',t)/ef(t); e=K.EF[(K.EF.arm==a)&(K.EF.cls==cl)]; ef=lambda t:np.where(t<20,K.look(e,'lo','eff',t),1.)
            H=lambda q,z=0:(lambda W:(np.histogram(q.ms,E,weights=W)[0],np.histogram(q.ms,E,weights=W**2)[0]))(w(q.ms.to_numpy())/(ef(q.ms.to_numpy()) if z else 1)); n,v=H(fs); i,vi=H(ps[ps.t_arr_ns2.abs()<200],div); o,vo=H(ps[ps.t_arr_ns2.between(240,480)],div); r=400/240; N+=n;V+=v;PR+=i-r*o;VP+=vi+r*r*vo
          for fl in(1.,.975):
            L=A_@(np.linalg.inv((A_[u].T/V[u])@A_[u])@(A_[u].T/V[u])@N[u])*np.where(u,1,fl); ql=PR[u].sum()/N[u].sum(); eql=VP[u].sum()**.5/N[u].sum()
            for lo,hi in((6,8),(8,10),(10,12),(12,16),(8,12),(12,25),(8,25)):
                k=(E[:-1]>=lo)&(E[1:]<=hi); cN=(N-L)[k].sum(); cP=(PR-ql*L)[k].sum(); pk=PK[(PK.arm==a)&(PK.lo>=lo)&(PK.hi<=hi)]; sh=pk.caps.sum()/pk.total.sum(); ex=REC[a]*(sh*g4+(1-sh)*g4*dict(A=.605,C=.66)[a]); O.append(dict(arm=a,half=h,div=div,fl=fl,lo=lo,hi=hi,q12B=100*ql,cap=100*cP/cN,err=100*np.hypot(VP[k].sum()**.5,eql*L[k].sum())/cN,exp=ex,ratio=100*cP/cN/ex,er=100*np.hypot(VP[k].sum()**.5,eql*L[k].sum())/cN/ex))
    print(a,'12B data %.3f expected %.3f +- %.3f'%(100*ql,b4*REC[a],eb*REC[a]))
O=pd.DataFrame(O); O.to_csv('pairs4b.csv',index=False); print(O[O.half=='all'].round(3).to_string())
for h in('all','even','odd'):
  for div in(0,1):
    for fl in(1.,.975): print(h,'second/eff' if div else 'as counted',fl,' | '.join('%g-%g: %.2f +- %.2f'%(lo,hi,(z.ratio/z.er**2).sum()/(1/z.er**2).sum(),(1/z.er**2).sum()**-.5) for (lo,hi),z in O[(O.half==h)&(O['div']==div)&(O.fl==fl)].groupby(['lo','hi'])))
