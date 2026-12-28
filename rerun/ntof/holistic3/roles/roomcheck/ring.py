from meas import *
import runpy,rsolve
t=np.linspace(0,2*np.pi,361); C=cam('0515_081914503')
for y in (-1150,-1200,-1250,-1300,-1350,-1400,-1445):
    u=C(np.c_[157.5*np.cos(t),0*t+y,157.5*np.sin(t)])[0]; print(y,'left %.0f right %.0f  bottom (%.0f,%.0f)'%(u[:,0].min(),u[:,0].max(),*u[u[:,1].argmax()]))
