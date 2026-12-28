from meas import *
C=cam('0515_081914503')
for uv,n in (((1066,1059),'inner front'),((1105,1040),'inner right'),((1132,1035),'outer right'),((1040,1052),'inner'),((1085,1056),'inner')):
    X=hit(C,uv,'y',-1150); print(n,np.round(X),'r',round(float(np.hypot(X[0],X[2]))))
t=np.linspace(0,2*np.pi,361)
for y in (-1270,-1285,-1300):
    u=C(np.c_[157.5*np.cos(t),0*t+y,157.5*np.sin(t)])[0]; k=[np.argmin(abs(u[:,0]-x)+1e3*(u[:,1]<1095)) for x in (1040,1060,1080)]; print(y,[tuple(np.round(u[i])) for i in k])
