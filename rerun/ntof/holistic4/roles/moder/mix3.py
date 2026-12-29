"""mix3.py -- 3He: largest share of the missing pulses that can come from material on the bars (or walls, liquid cells), the rest from all round; share with a wall pulse, same arm, other arm (hard's values for the missing part); and liquid coincidences by arm and period -> mix3.csv"""
import pandas as pd,numpy as np
t=pd.concat([pd.read_csv('../hard/topo.csv'),pd.read_csv('topo2.csv')]).set_index('src'); d=np.array([.148,.0145,.0048]); e=np.array([.009,.0017,.0008]); R=[]
for el,(b,w) in dict(Fe=('f_bar','f_world'),Cu=('u_bar','u_world'),Cl=('c_bar','c_world'),Fe_wall=('f_wall','f_world'),Fe_liquid=('f_ls','f_world')).items():
    v=lambda s:t.loc[s,['P','same','other']].to_numpy(float); u=lambda s:t.loc[s,['eP','esame','eother']].to_numpy(float); f=np.linspace(0,1,201); c=np.array([(((x*v(b)+(1-x)*v(w)-d)**2)/(e**2+(x*u(b))**2+((1-x)*u(w))**2)).sum() for x in f]); i=c.argmin(); R.append(dict(src=el,best=f[i],chi2=c[i],up95=f[c<c[i]+3.84].max(),alone=c[-1],round_alone=c[0]))
R=pd.DataFrame(R); R.to_csv('mix3.csv',index=False); print(R.round(2).to_string())
l=pd.read_csv('../hard/liq.csv'); l['arm']=l.bar.str[0]; g=l[l.th==30].groupby(['per','arm'])[['n','on','off']].sum(); g['pct']=100*(g.on-g.off)/(g.n-g.off); g['err']=100*np.sqrt(g.on+g.off/4)/g.n; print(g.round(2).to_string())
