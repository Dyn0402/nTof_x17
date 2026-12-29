"""fin.py -- energy-time fit corrected for the adopted gain loss (-.3 +- .3 % at 20 ms, T 10-40 ms); run halves and pulse types for the time-only fit with the measured tail; combination -> final.csv"""
from tail import *; import tail; Q=[]
for x in(-.3,-.6,-.4):
    for T_ in(10,20,40): setE(corrected(lambda i,E,t:x*np.exp(-(t-20)/T_))); a=f2(2); Q.append((x,T_,a[0],a[1],a[2])); print('E-t from 3.3 MeV corrected',x,T_,np.round(a,2),flush=True)
setE(corrected(None)); a0=f2(2); print('uncorrected',np.round(a0,2)); q=np.array([[y[2] for y in Q if y[0]==x] for x in(-.3,-.6,-.4)]); et_=q[0].mean(); print('corrected mean',et_,'gain error',(q[1].mean()-et_),'T spread',q[0].std())
h=RUN<=np.median(RUN); go('first half of the runs',runs=h); go('second half',runs=~h)
for lab,r in(('first half',h),('second half',~h),('even',RUN%2==0),('odd',RUN%2==1)): print('E-t uncorrected',lab,np.round(f2(2,runs=r),2)); 
for lab,c in(('dedicated',(1,)),('parasitic',(0,))): print('time-only power law',lab,np.round(f1(cls=c),2))
to=(29.26+29.72)/2
eto=np.sqrt(.23**2+.17**2+.10**2+.12**2+.05**2); eet=np.sqrt(.17**2+.10**2+abs(q[1].mean()-et_)**2+.15**2+q[0].std()**2)
# correlations: 8Li common; the rest taken as independent
m=(to+et_)/2; e=np.sqrt(.17**2+.10**2+((.23**2+.12**2+.05**2)+(eet**2-.17**2-.10**2))/4); ln2=np.log(2)
print(f'time-only {to:.2f}+-{eto:.2f}, energy-time {et_:.2f}+-{eet:.2f}; recipe mean tau {m:.2f}+-{e:.2f} T1/2 {m*ln2:.2f}+-{e*ln2:.2f}; measured tail alone 29.26 -> {29.26*ln2:.2f}+-{np.sqrt(.17**2+.1**2+.12**2+.08**2+.05**2+.10**2)*ln2:.2f}')
