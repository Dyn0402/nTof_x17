"""step.py -- is the step of 7 August a step or the last run?  weighted means with the excess scatter as error -> stdout"""
import pandas as pd,numpy as np
D=pd.read_csv('stab_run.csv'); D=D[(D.split=='all')&(D.run>=84)]
for q in ('late triggers per 7e12 p','capture triggers per 7e12 p'):
    d=D[(D.q==q)&(D.arm=='sum')].dropna().sort_values('t0'); x=.010*d.y.mean(); w=1/(d.e**2+x*x); late=d.date>='08-07'
    m=lambda k:((d.y*w)[k].sum()/w[k].sum(),w[k].sum()**-.5)
    a=m(~late); base=m((d.date>='07-28')&~late)
    for n,k in (('all runs from 7 Aug',late),('without the last run',late&(d.run!=d.run.iloc[-1])),('last run alone %d'%d.run.iloc[-1],d.run==d.run.iloc[-1])): b=m(k); print(q,n,'%.2f +- %.2f %%'%(100*(b[0]/a[0]-1),100*np.hypot(a[1],b[1])/a[0]))
    print(d.tail(7)[['run','date','y','e']].round(3).to_string())
