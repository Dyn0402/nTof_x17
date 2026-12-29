"""slices.py -- transfer curve 224457 -> 224570 at equal rate per proton, in slices of time after the flash; law without (F) and with (P) the loss of 20 July, one free gain per slice. -> slices.csv"""
import s5; from s5 import *; s5.STEP.update(C1=.970,C2=.894,D1=.854,D2=.900); O=[]; g_=np.geomspace(.5,8000,20001)
for b in BARS:
    for t0,t1 in((2.,3.5),(3.5,6.),(6.,11.),(11.,19.5)):
        w=np.log(t1/t0)/np.log(11/2.); Kq=np.geomspace(300,1.2,16)*w*(1. if t1<12 else .5); a,ea,_=ranks(224457,b,Kq,t0,t1); m,e,_=ranks(224570,b,Kq,t0,t1); k=(a>LO)&(m>LO)&(a>0); x=np.interp(a,law(g_,b,V57[b],'T'),g_); e=np.hypot(e,ea/a*m); r=dict(bar=b,t=f'{t0:g}-{t1:g}')
        for P in'FP':
            h=lambda lg:(((m-law(np.exp(lg)*x,b,VP[b],P))/e)[k]**2).sum(); q=min((minimize_scalar(h,bounds=(c,c+1.2),method='bounded') for c in(-1.,-.2,.6)),key=lambda q:q.fun); z=(m/law(np.exp(q.x)*x,b,VP[b],P)-1)[k]; r|={f'chi2_{P}':q.fun,f'gain_{P}':np.exp(q.x),f'top_{P}':z[-3:].mean()*100}
        r['ndf']=k.sum()-1; r['m_top']=m[k][-1]; O.append(r)
O=pd.DataFrame(O); O.to_csv('slices.csv',index=False); print(O.round(2).to_string(index=False))
