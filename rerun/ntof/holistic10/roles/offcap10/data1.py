"""data1.py -- own-trigger tracks of A and C per 7e12 protons, on (|px| < 40 mm) and off the capsule, by time and pulse class: in-time window -150..300 ns, unrelated tracks from the sideband 300..600 ns (flat in arrival time), live time and early efficiency corrected, late part (12B + constant, fit 34-74 ms) removed -> data1.csv, tracks.parquet"""
import sys,os; C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; os.chdir(C4); sys.path.insert(0,C4); import numpy as np,pandas as pd; from rates import live,eff,TAU
ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; D=pd.read_csv('den.csv'); ACC=float(os.environ.get('ACC','1.')); T1,T2,S1,S2=-150,300,300,600
X=lambda lo,hi:TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/(hi-lo); E=np.r_[3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,23,26,30,34,37,40,45,50,55,60,65,70,74.]
def tracks():
    f=ME+'tracks.parquet'
    if os.path.exists(f): return pd.read_parquet(f)
    d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','trig_A','trig_B','trig_C','trig_D','point_like','q_total','q_rel','t_arr_ns','wall_mv_this_arm','plastic_mv_this_arm','path_len_mm']); d=d[d.arm.isin(['A','C'])&~d.point_like&(d.intensity_e10>50)&(d.ms>3)].sort_values('q_total',ascending=False,kind='stable').drop_duplicates(['tag','event_id','arm']); d['px']=d.x_local-239.6*d.tanx; d['py']=d.y_local-239.6*d.tany; d['ded']=d.intensity_e10>=600; d['w']=0.; d=d.reset_index(drop=True)
    for a in 'AC':
        m=(d.arm==a)&d.trig_this_arm&d.ms.between(40,74); M=(d.arm==a); d.loc[M,'px']-=d.px[m].median(); d.loc[M,'py']-=d.py[m].median()
        for c in(True,False): k=np.flatnonzero(M&(d.ded==c)); t=d.ms.to_numpy()[k]; n='ded' if c else 'par'; d.loc[k,'w']=1/live(n,t)[0]/np.maximum(eff(a,n,t)[0],1e-3)
    d.to_parquet(f); return d
def prot(a,c): return D[(D.arm==a)&(D.cls==c)].drop_duplicates('odd').protons.sum()/7e12
def fitlate(h,v,edges):
    """h, v per ms and pulse in bins 'edges'; late level in every bin"""
    lo,hi=edges[:-1],edges[1:]; L=lo>=34; A=np.c_[X(lo,hi),np.ones(len(lo))]; W=1/np.maximum(v[L],1e-12); C=np.linalg.inv((A[L].T*W)@A[L]); p=C@(A[L].T*W)@h[L]; return A@p,np.sqrt(((A@C)*A).sum(1)),p
if __name__=='__main__':
    d=tracks(); d=d[d.trig_this_arm]; O=[]; dt=np.diff(E)
    for a in 'AC':
        for c in('ded','par'):
            q=d[(d.arm==a)&(d.ded==(c=='ded'))]; P=prot(a,c); it=q.t_arr_ns.between(T1,T2); sb=q.t_arr_ns.between(S1,S2); R=ACC*(T2-T1)/(S2-S1)
            for nm,m in(('on',q.px.abs()<=40),('off',q.px.abs()>40)):
                H=lambda s,p=1:np.histogram(q.ms[m&s],E,weights=q.w[m&s]**p)[0]
                r=H(it)/P/dt; u=R*H(sb)/P/dt; y=r-u; v=(H(it,2)+R*R*H(sb,2))/P**2/dt**2; late,el,p=fitlate(y,v,E)
                for i in range(len(dt)): O.append(dict(arm=a,cls=c,sel=nm,lo=E[i],hi=E[i+1],raw=r[i],unrel=u[i],late=late[i],cap=y[i]-late[i],err=np.hypot(v[i]**.5,el[i]),b12=p[0],const=p[1]))
    O=pd.DataFrame(O); O.to_csv(ME+f'data1{os.environ.get("TAG","")}.csv',index=False); pd.set_option('display.width',220)
    for k in('raw','unrel','late','cap','err'): print(k); print(O[O.lo<34].pivot_table(index='lo',columns=['sel','arm','cls'],values=k).round(3).to_string())
    print(O.drop_duplicates(['arm','cls','sel'])[['arm','cls','sel','b12','const']])
