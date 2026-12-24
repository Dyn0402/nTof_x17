"""cap.py -- (1) track yield per trigger, wall/plastic, pointing, singles properties vs time; (2) pair fraction decomposed on the measured clock shares"""
from lib import *
z=np.load('clock_pairs.npz'); A=z['A'].astype(float); nb=float(z['nb']); t0,t1=A.T; t1=np.where(np.isnan(t1)|(t1>74.9),np.inf,t1)
E=np.array([8,10,12,13,14,15,16,18,20,22.5,25,30,35,40,45,50,55,60,67,74.])
s=t0+.22; en=np.minimum(t1,74.9); ok=en>s; L=np.array([(np.minimum(en[ok],x)-np.minimum(s[ok],x)).sum() for x in E]); R=np.histogram(t1[t1>s],E)[0]/np.diff(L)*1e3
ntr=np.histogram(t0,E)[0]; mid=np.array([.5*(a+b) for a,b in zip(E[:-1],E[1:])])
B25=(R[(E[:-1]>=40)&(E[:-1]<60)]-25).sum()/np.exp(-(mid[(E[:-1]>=40)&(E[:-1]<60)]-25)/29.14).sum()
avg=np.array([29.14*(np.exp(-(a-25)/29.14)-np.exp(-(b-25)/29.14))/(b-a) for a,b in zip(E[:-1],E[1:])])
beta=B25*avg; cap=R-25-beta; print('B25',B25)
rows=[]
for a in 'AC':
    d=get(['gated','x_t0','y_t0','angle_calibrated','dca_source_mm','target_y_mm','tanx','tany','wall_'+a,'plastic_'+a,'x_local','y_local','chi2dof_x','x_q_sum','q_per_len'],a) if 0 else None
    t=pq.read_table(D+'trk_AC.parquet',columns=['run','subrun','event_id','t_since_flash_ns','cosmic','gated','x_t0','y_t0','angle_calibrated','dca_source_mm','wall_'+a,'plastic_'+a,'x_local','y_local','chi2dof_x','q_per_len'],filters=[('arm','=',a),('t_since_flash_ns','>=',8e6),('gated','=',True)],read_dictionary=['run','subrun']).to_pandas()
    t=t[~t.run.isin(PRE)&~t.cosmic&t.angle_calibrated&(t.x_t0<=300)&(t.y_t0<=300)]; t['ms']=t.t_since_flash_ns/1e6
    t['ev']=(t.run.cat.codes.astype('int64')*1000+t.subrun.cat.codes)*10**9+t.event_id; t['n']=t.groupby('ev').ms.transform('size'); 
    if a=='A': t.to_parquet('gA.parquet')
    else: t.to_parquet('gC.parquet')
    e=t.drop_duplicates('ev'); w=e[e['wall_'+a]&e['plastic_'+a]]
    for lab,q in (('all',e),('own arm fired',w)):
        n1=np.histogram(q.ms,E)[0]; n2=np.histogram(q.ms[q.n>=2],E)[0]
        for i in range(len(mid)): rows.append(dict(arm=a,sel=lab,lo=E[i],hi=E[i+1],R=R[i],cap=cap[i]/R[i],beta=beta[i]/R[i],cos=25/R[i],n1=n1[i],n2=n2[i],f=100*n2[i]/n1[i],ferr=100*n2[i]**.5/n1[i],trk_per_trig=n1[i]/ntr[i],dca40=(q.dca_source_mm[(q.ms>=E[i])&(q.ms<E[i+1])]<40).mean(),chi=q.chi2dof_x[(q.ms>=E[i])&(q.ms<E[i+1])].median()))
T=pd.DataFrame(rows); T.to_csv('cap.csv',index=False); print(T.round(3).to_string())
