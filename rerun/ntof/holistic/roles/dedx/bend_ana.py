import pandas as pd,numpy as np,sys
from lever_sim import auc
s68=lambda x:(np.nanquantile(x,.84)-np.nanquantile(x,.16))/2
d=pd.read_parquet('bend_A.parquet'); print(len(d),'both views',(d.x_ok.fillna(False).astype(bool)&d.y_ok.fillna(False).astype(bool)).mean())
sx=np.corrcoef(d.s_u[d.x_b_s.notna()&(d.ke>.8)&(d.ke<4)],d.x_b_s[d.x_b_s.notna()&(d.ke>.8)&(d.ke<4)])[0,1]; print('corr',sx,'y',d[['s_v','y_b_s']][(d.ke>.8)&(d.ke<4)].corr().iloc[0,1])
sgx=np.sign(d[['s_u','x_b_s']].corr(method='spearman').iloc[0,1]); sgy=np.sign(d[['s_v','y_b_s']].corr(method='spearman').iloc[0,1])
tgx=np.sign(d[['ttan_u','x_tan_theta']].corr(method='spearman').iloc[0,1]); tgy=np.sign(d[['ttan_v','y_tan_theta']].corr(method='spearman').iloc[0,1])
d['rx']=sgx*d.x_b_s-d.s_u; d['ry']=sgy*d.y_b_s-d.s_v; d['ax']=tgx*d.x_tan_theta-d.ttan_u; d['ay']=tgy*d.y_tan_theta-d.ttan_v; d['S']=np.sqrt((d.x_b_s**2+d.y_b_s**2)/2); d['dchi']=(d.x_b_chi_line-d.x_b_chi_bend+d.y_b_chi_line-d.y_b_chi_bend); d['c2']=(d.x_b_chi_line/d.x_b_dof+d.y_b_chi_line/d.y_b_dof)/2; d['dq']=d.dchi/(d.x_q_sum+d.y_q_sum)
L=[]; ed=[.3,.5,.8,1.2,1.7,2.4,3.4,4.6,6.5,9,13]
for lo,hi in zip(ed[:-1],ed[1:]):
    x=d[d.ke.between(lo,hi)]; L.append(dict(ke=x.ke.median(),n=len(x),ok=x.S.notna().mean(),true_sag=s68(np.r_[x.s_u,x.s_v]),meas_x=s68(x.x_b_s),meas_y=s68(x.y_b_s),res_x=s68(x.rx),res_y=s68(x.ry),err_x=x.x_b_s_err.median(),dtan_x=s68(x.ax),dtan_y=s68(x.ay),dchi=x.dchi.median(),c2=x.c2.median(),q=((x.x_q_sum+x.y_q_sum)/np.sqrt(1+x.x_tan_theta**2+x.y_tan_theta**2)).median()))
T=pd.DataFrame(L); print(T.round(3).to_string()); T.to_csv('bend_res.csv',index=False)
d['Q']=(d.x_q_sum+d.y_q_sum)/np.sqrt(1+d.x_tan_theta**2+d.y_tan_theta**2); g=lambda a,b:d[d.ke.between(a,b)&d.S.notna()&d.Q.notna()]
P=[]
for n,(a,b) in {'1 vs 2':((.8,1.2),(1.7,2.4)),'1 vs 5':((.8,1.2),(4.6,6.5)),'2 vs 5':((1.7,2.4),(4.6,6.5)),'0.4 vs 5':((.3,.5),(4.6,6.5)),'5 vs 10':((4.6,6.5),(9,13)),'<2.4 vs >4.6':((.3,2.4),(4.6,13))}.items():
    A,B=g(*a),g(*b); r=dict(pair=n,nA=len(A),nB=len(B))
    for v in ('S','dchi','c2','Q'): r[v]=auc(B[v].to_numpy(),A[v].to_numpy())
    r['S_eff10']=(A.S>B.S.quantile(.9)).mean(); P.append(r)
P=pd.DataFrame(P); print(P.round(3).to_string()); P.to_csv('bend_auc.csv',index=False)
