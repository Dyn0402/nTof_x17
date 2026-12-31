"""earlyana.py -- second tracks against time: page's subtraction, by class, and three other estimates of the unrelated tracks"""
import pandas as pd,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; E=np.array([8,9,10,12,14,18,25,40,76.]); KE={'A':.83,'C':.74}; d=pd.read_parquet(H+'early_tracks.parquet'); d=d[d.ms>=8]; s=pd.read_parquet(H+'early_silent.parquet'); s=s[s.ms>=8]; d['pl']=d.point_like.fillna(False).astype(bool); fine=np.r_[np.arange(8,14,.25),np.arange(14,25,1),np.arange(25,77,3)]; out=[]; rng=np.random.default_rng(1)
ded=lambda x:x.intensity_e10>600
for a in 'AC':
    g=d[d.arm==a]; o=g[g.own].copy(); k=o.groupby(['tag','event_id'],sort=False); o['n']=k.ms.transform('size'); o['anyp']=k.pl.transform('max'); o['ev']=k.ngroup(); ev=o.drop_duplicates('ev'); q=o[(o.n==2)&~o.anyp].sort_values('ev'); i,j=q.iloc[::2],q.iloc[1::2]; P=i[['ev','ms','intensity_e10','nrun']].reset_index(drop=True); P['dt']=(i.t_arr_ns.to_numpy()-j.t_arr_ns.to_numpy()); P['sep']=np.maximum(abs(i.x_local.to_numpy()-j.x_local.to_numpy()),abs(i.y_local.to_numpy()-j.y_local.to_numpy())); P['tm']=np.where(abs(i.t_arr_ns.to_numpy())>abs(j.t_arr_ns.to_numpy()),i.t_arr_ns.to_numpy(),j.t_arr_ns.to_numpy())
    P.assign(arm=a).to_parquet(H+f'pairs_early_{a}.parquet'); sl=g[~g.own&~g.pl]
    for lab,f in (('all',lambda x:x.ms>0),('ded',ded),('par',lambda x:~ded(x))):
        e_,p_,l_,t_=ev[f(ev)],P[f(P)],sl[f(sl)],s[f(s)]; den=l_[l_.t_arr_ns.between(240,480)]; hi=l_[l_.t_arr_ns>480]; hh=lambda x,b=E:np.histogram(x,b)[0].astype(float)
        N=hh(e_.ms); n2=hh(p_.ms); NS=hh(t_.ms); r0=(2.5*hh(den.ms)+hh(hi.ms))/NS; er=np.hypot(2.5*hh(den.ms)**.5,hh(hi.ms)**.5)/NS
        # rate in fine time bins, weighted with the own events
        Nf,Sf=hh(e_.ms,fine),hh(t_.ms,fine); rf=(2.5*hh(den.ms,fine)+hh(hi.ms,fine))/np.maximum(Sf,1); mid=(fine[1:]+fine[:-1])/2; b=np.digitize(mid,E)-1; r1=np.array([(rf*Nf)[b==x].sum()/Nf[b==x].sum() for x in range(len(E)-1)])
        # own pairs: central part and side band
        A=abs(p_['dt']); c=hh(p_.ms[A<120]); sb=hh(p_.ms[(A>240)&(A<480)]); 
        # predicted side band of own pairs with the time of the second track (own events): t 240..480
        lt=hh(p_.ms[p_.tm.between(240,480)]); 
        for x in range(len(E)-1): out.append(dict(arm=a,cl=lab,lo=E[x],hi=E[x+1],N=int(N[x]),raw=100*n2[x]/N[x],unrel=100*KE[a]*r0[x],e_un=100*KE[a]*er[x],unrel_fine=100*KE[a]*r1[x],real=100*(n2[x]/N[x]-KE[a]*r1[x]),e=100*np.hypot(n2[x]**.5/N[x],KE[a]*er[x]),late_seen=100*lt[x]/N[x],e_late=100*lt[x]**.5/N[x],late_pred=100*KE[a]*hh(den.ms)[x]/NS[x],centre=100*c[x]/N[x],e_c=100*c[x]**.5/N[x],side=100*sb[x]/N[x],e_s=100*sb[x]**.5/N[x]))
o=pd.DataFrame(out); o.to_csv(H+'early.csv',index=False); print(o[o.cl=='all'].drop(columns='cl').round(3).to_string()); print(o[(o.cl!='all')&(o.lo<18)][['arm','cl','lo','N','raw','unrel_fine','real','e','late_seen','e_late','late_pred','centre','side']].round(3).to_string())
