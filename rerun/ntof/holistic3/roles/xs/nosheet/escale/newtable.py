"""newtable.py -- plastic curves with the 12B sample without the rear sheets: mean of the even-run fits with and without the 2.2 MeV step (method of escale/final.py). Errors kept from escale. -> tables/plastic.csv, scale_change.csv"""
from ll import *; from scipy.optimize import curve_fit
G=np.array([.5,1,1.5,2,2.5,3,3.5,4,5,6,8.]); P=pd.read_csv(E+'tables/plastic.csv').set_index('bar'); rd=lambda t:pd.read_csv(t).set_index('bar'); N1,N2=rd(H+'joint_ns_even.csv'),rd(H+'joint_ns_even_u_h0.csv'); O1,O2=rd(E+'joint_r_even.csv'),rd(E+'joint_r_even_u_h0.csv'); Q=P.copy(); R=[]
for b in BARS:
    m=(mv(G,N1.k[b],N1.c[b])+mv(G,N2.k[b],N2.c[b]))/2; (k,c),_=curve_fit(mv,G,m,p0=(N1.k[b],N1.c[b])); Q.loc[b,['k','c','a','b']]=k,c,(N1.a[b]+N2.a[b])/2,(N1.b[b]+N2.b[b])/2
    for g,v in zip(G,m): Q.loc[b,f'mV_{g:g}']=v
    T=EP[b]; r=dict(bar=b,edge_old=inv(T,P.k[b],P.c[b])/1.012,edge_new=inv(T,k,c)/1.012,**{f'mV_ratio_{g:g}':mv(g,k,c)/mv(g,P.k[b],P.c[b]) for g in(1.,2.2,3.5,5.,8.)},x_b12_old=O1.x_b12[b],x_b12_new=N1.x_b12[b],x_b12_old_noh=O2.x_b12[b],x_b12_new_noh=N2.x_b12[b],chi2_old=O1.chi2[b],chi2_new=N1.chi2[b],gsrc_old=O1.g_src[b],gsrc_new=N1.g_src[b]); R.append(r)
Q.to_csv(H+'tables/plastic.csv'); R=pd.DataFrame(R); R.to_csv(H+'scale_change.csv',index=False); print(R.round(3).to_string()); print(R.mean(numeric_only=True).round(3).to_string())
