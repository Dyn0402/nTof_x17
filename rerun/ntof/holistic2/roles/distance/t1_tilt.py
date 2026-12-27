import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1_joint import *
b6=dict(t0=.1,t1=.6,xm=150)
for R in 'AC':
    e,p=getdata(R,b6)
    for lab,m in (('y_O>30',p.yo>30),('|y_O|<60',abs(p.yo)<60),('y_O<-30',p.yo<-30)):
        f,_=fit(R,b6,dt=(e,p[m.values])); print(R,lab,{k:round(float(f[k]),2) for k in('dD','dB','nD','nB')},flush=True)
