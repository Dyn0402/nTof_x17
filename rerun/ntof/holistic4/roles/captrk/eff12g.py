"""eff12g.py -- (1) gain of the plastics in 12-34 ms relative to 34-74 ms with a = table, no captures above 5 MeV assumed free; (2) efficiency factor at 5-8, 8-12 and 5-12 ms at gain GA +- EG, spectrum fit (a, c free) from Emin = 5, 6, 7 and simple counts above 8, 8.5, 9 MeV -> eff12g.csv"""
from eff12fit import *
if __name__=='__main__':
    LK=leak(); D=data('tube'); O=[]; G=np.linspace(.98,1.02,81)
    for a in 'AC':
        for WL in ((14,20),(20,27),(27,34)):
            q=D[D.arm==a]; B=np.arange(5,12.1,.5); r=[]
            # a fixed to 1, captures free: chi2 against gain
            t=q.ms.to_numpy(); L=t>=34; e=q.En.to_numpy(); w=(q.w*q.sb).to_numpy(); y=np.histogram(t,E,weights=w)[0]; v=np.histogram(t,E,weights=w*w)[0]; u=E[:-1]>=34; A=np.c_[XT,DT]; C=np.linalg.inv((A[u].T/v[u])@A[u]); p=C@(A[u].T/v[u])@y[u]; k=np.r_[TAU*(np.exp(-WL[0]/TAU)-np.exp(-WL[1]/TAU)),WL[1]-WL[0]]; nom=(k@p)/y[u].sum(); m=(t>=WL[0])&(t<WL[1]); Y=np.histogram(e[m],B,weights=w[m])[0]; V=np.histogram(e[m],B,weights=w[m]**2)[0]+nom**2*np.histogram(e[L],B,weights=w[L]**2)[0]; cl,cc=cumh(e[L],w[L]),cumh(LK[a],np.ones(len(LK[a]))); T=lambda c,g:np.diff(np.interp(B/g,FB,c))
            for g in G: x=T(cc,g)/V**.5; z=(Y-nom*T(cl,g))/V**.5; c=(x@z)/(x@x); r.append(((z-c*x)**2).sum())
            r=np.array(r); i=int(np.clip(r.argmin(),5,75)); pf=np.polyfit(G[i-5:i+6]-G[i],r[i-5:i+6],2); print(a,WL,'gain %.4f +- %.4f chi2 %.1f/%d'%(G[i]-pf[1]/2/pf[0],pf[0]**-.5,r.min(),len(Y)-2))
    GA,EG=.996,.007
    for a in 'AC':
        for cl in ('par','ded'):
            q=D[(D.arm==a)&(D.ded==(cl=='ded'))]
            for WL in ((5,8),(8,12),(5,12),(20,34)):
                tw=tabw(q,a,cl,WL)
                for em in (5.,6.,7.):
                    B=np.r_[np.arange(em,9.01,.4),9.8,10.6,11.6,13.5]; f=lambda g,H=1.:fit(q,LK[a],WL,B,g,H); r=f(GA); O.append(dict(arm=a,cls=cl,lo=WL[0],hi=WL[1],meth=f'fit {em:.0f}',fac=r['a']/tw,e=r['ea']/tw,dg=(f(GA+EG)['a']-f(GA-EG)['a'])/2/tw,dH=(f(GA,1.015)['a']-f(GA,.985)['a'])/2/tw,chi2=r['chi2'],ndf=r['ndf']))
    O=pd.DataFrame(O); O.to_csv('eff12g.csv',index=False); pd.set_option('display.width',200); print(O.round(3).to_string())
    for k,z in O.groupby(['meth','lo','hi']): w=1/z.e**2; m=(z.fac*w).sum()/w.sum(); print(k,'fac %.3f +- %.3f stat, chi2 %.1f/3, gain +.7%%: %+.3f, capture scale +1.5%%: %+.3f'%(m,w.sum()**-.5,(((z.fac-m)/z.e)**2).sum(),(z.dg*w).sum()/w.sum(),(z.dH*w).sum()/w.sum()))
