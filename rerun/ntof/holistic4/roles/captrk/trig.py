"""trig.py -- capture part of own-arm triggers of A and C (den.csv, dead-time corrected; late fit 34-74 ms: 12B + constant) and tracks per capture trigger; predicted captures in the capsule's aluminium per nominal pulse and ms (flux.py, 19.65 m, ray-traced Geant4 capture probability) -> trig.csv, capsflux.csv"""
from rates import *; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1]); NP=n[(c>=.001)&(c<=.05)].sum(); q=pd.read_parquet('cappts.parquet'); t=19.65/np.sqrt(2*q.neutron_E_eV*1.602177e-19/1.674927e-27)*1e3
E=np.r_[8,9,10,11,12,13,14,15,16,18,20,22,25,28,31,34,37,40,45,50,55,60,65,70,74.]; cp=np.histogram(t,E,weights=q.weight)[0]*NP/3.2e6/np.diff(E); pd.DataFrame(dict(lo=E[:-1],hi=E[1:],cap_per_ms=cp)).to_csv('capsflux.csv',index=False); print('neutrons 1-50 meV per pulse %.3e'%NP)
D=pd.read_csv('den.csv'); R=pd.read_csv('rates.csv'); X=lambda lo,hi:TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/(hi-lo); O=[]
for a in 'AC':
    for cl in ('ded','par'):
        z=D[(D.arm==a)&(D.cls==cl)]; P=z.drop_duplicates('odd').protons.sum()/7e12; m=((z.lo+z.hi)/2).to_numpy(); w=1/live(cl,m)[0]; r=np.histogram(m,E,weights=z.own*w)[0]/P/np.diff(E); er=np.sqrt(np.histogram(m,E,weights=z.own*w*w)[0])/P/np.diff(E); er=np.hypot(er,.002*r)
        u=E[:-1]>=34; A=np.c_[X(E[:-1],E[1:]),np.ones(len(r))]; W=1/er[u]**2; C=np.linalg.inv((A[u].T*W)@A[u]); p=C@(A[u].T*W)@r[u]; chi=(W*(r[u]-A[u]@p)**2).sum(); late=A@p; el=np.sqrt(((A@C)*A).sum(1)); print(a,cl,'12B %.3f const %.3f chi2 %.1f/%d'%(*p,chi,u.sum()-2))
        for i in range(len(r)):
            if E[i]<34: O.append(dict(arm=a,cls=cl,lo=E[i],hi=E[i+1],trig=r[i],late=late[i],cap=r[i]-late[i],ecap=np.hypot(er[i],el[i]),pred=cp[i]))
O=pd.DataFrame(O); K=R[(R.half=='all')]
for s in ('pt','off','all'): k=K[K.sel==s][['arm','cls','lo','hi','cap','ecap']].rename(columns=dict(cap='t_'+s,ecap='e_'+s)); O=O.merge(k,on=['arm','cls','lo','hi'],how='left')
O['tpt']=O.t_all/O.cap; O['pt_per_cap']=1e5*O.t_pt/O.pred; O['all_per_cap']=1e5*O.t_all/O.pred; O['trig_per_cap']=1e5*O.cap/O.pred; O.to_csv('trig.csv',index=False); print(O.round(3).to_string())
