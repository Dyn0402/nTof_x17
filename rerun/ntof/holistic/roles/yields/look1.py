import sys; from lib import *
z=load(sys.argv[1]); P=z['P']; nb=len(z['bunches']); L=P[P['t_us']>8000]
for a in range(4):
    q=L[(L['arm']==a)&(L['w']>=WT[a])&(L['p']>=PT[a])]; h=np.histogram(q['dt'],np.arange(-400,401,25))[0]; print(ARM[a],len(q),peak(q['dt']),h)
T=trig(P); 
pi=dict(zip(z['pk_BunchNumber'],z['pk_PulseIntensity'])); I=np.array([pi[b] for b in z['bunches']]); print('bunches',nb,'mean I',I.mean()/1e12)
B=np.r_[1,2,3,4,5,6,8,10,12,15,20,25,30,40,50,60,70,80]
print('kHz/arm'); [print(ARM[a],np.round(np.histogram(T['t'][T['a']==a],B)[0]/np.diff(B)/nb,3)) for a in range(4)]
S=trig(P,shift=150.); print('acc',np.round(np.histogram(S['t'],B)[0]/np.diff(B)/nb,3))
