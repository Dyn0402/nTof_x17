"""newscale.py -- plastic calibration with the 12B sample of the right vertex list: mean of escale's even-run fits with and without the 2.2 MeV step (method of final.py), errors kept from escale's table. -> escale2/tables_new/, scale_change.csv"""
import numpy as np,pandas as pd,os,shutil; from scipy.optimize import curve_fit
H='/media/dylan/data/x17/holistic2/yield/escale2/'; os.makedirs(H+'tables_new',exist_ok=True); [shutil.copy(H+f'tables/{f}.csv',H+f'tables_new/{f}.csv') for f in('wall','edges')]
E1,E2=(pd.read_csv(H+f'joint_{t}.csv').set_index('bar') for t in('even','even_u_h0')); P=pd.read_csv(H+'tables/plastic.csv').set_index('bar'); ED=pd.read_csv(H+'tables/edges.csv').set_index('ch'); G=np.array([.5,1,1.5,2,2.5,3,3.5,4,5,6,8.]); mv=lambda L,k,c:k*L/(1+c*L); Q=P.copy(); R=[]
for b in P.index:
    m=(mv(G,E1.k[b],E1.c[b])+mv(G,E2.k[b],E2.c[b]))/2; (k,c),_=curve_fit(mv,G,m,p0=(E1.k[b],E1.c[b])); Q.loc[b,['k','c','a','b']]=k,c,(E1.a[b]+E2.a[b])/2,(E1.b[b]+E2.b[b])/2
    for g,v in zip(G,m): Q.loc[b,f'mV_{g:g}']=v
    T=ED.edge_mV[b]; inv=lambda m,k,c:m/k/(1-c*m/k)/1.012; R.append(dict(bar=b,edge_old=inv(T,P.k[b],P.c[b]),edge_new=inv(T,k,c),err_old=ED.err[b],ratio_mV_33=mv(3.34,k,c)/mv(3.34,P.k[b],P.c[b]),ratio_mV_6=mv(6.07,k,c)/mv(6.07,P.k[b],P.c[b]),chi2_new=E1.chi2[b],x_b12=E1.x_b12[b],fcapt=E1.fcapt[b]))
Q.to_csv(H+'tables_new/plastic.csv'); R=pd.DataFrame(R); o=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/joint_even.csv').set_index('bar'); R['chi2_escale']=o.chi2.to_numpy(); R['fcapt_escale']=o.fcapt.to_numpy(); R.to_csv('scale_change.csv',index=False); print(R.round(3).to_string())
