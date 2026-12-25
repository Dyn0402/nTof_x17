from lib import *
z=load(224640); nb=len(z['bunches']); pi=dict(zip(z['pk_BunchNumber'],z['pk_PulseIntensity'])); I=np.array([pi[b] for b in z['bunches']]).sum()/7e12
B=np.r_[1,2,3,4,5,6,8,10,12,15,20,25,30,40.]; T=trig(z['P']); S=trig(z['P'],shift=150.)
n=np.histogram(T['t'],B)[0]; s=np.histogram(S['t'],B)[0]; g,ge=g4cap(B); g2,_=g4cap(B,ep=3.2)
b12=100*np.diff(-np.exp(-B/29.14))
for i in range(len(B)-1): print(f'{B[i]:4.0f}-{B[i+1]:4.0f} data {n[i]/I:7.2f} acc {s[i]/I:6.2f}  12B~{b12[i]:5.2f} g4cap {g[i]:6.3f}+-{ge[i]:.3f}  (3.2MeV) {g2[i]:6.3f}  ratio {(n[i]-s[i])/I/g[i] if g[i] else 0:.1f} cap-12B ratio {((n[i]-s[i])/I-b12[i])/max(g[i],1e-9):.1f}  E {E_of_t(B[i])*1e3:.1f} meV')
print('singles kHz: wall A-D, plast'); 
for lo,hi in((1,2),(3,4),(5,6),(8,10),(15,16),(20,30),(60,70)):
    m=(z['TB'][:-1]>=lo*.999e6)&(z['TB'][1:]<=hi*1.001e6); print(lo,(z['HW'][:,m].sum(1)/nb/(hi-lo)).round(1),(z['HP'].sum(1)[:,m].sum(1)/nb/(hi-lo)).round(1))
