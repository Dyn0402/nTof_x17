import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from vol import al,cf
v=np.load('joint.npz'); b=v; R=v['x'][6:]; L=v['x'][5]; kn=v['kn']
P=lambda c,z0: (z0+np.r_[0,np.cumsum([q[2] for q in c])],2*np.r_[c[0][0],[q[1] for q in c]])
f,a=plt.subplots(figsize=(7.5,4.6)); 
for i,m in ((0,'o'),(1,'s')):
    n='AB'[i]; a.plot(b[n+'1'],2*abs(b[n+'0']),m,ms=2.2,alpha=.45,label=f'edges, photo {"AB"[i]} (15 May), left and right')
a.plot(np.r_[0,kn,L],np.r_[0,2*R,3.2],'k',lw=1.6,label='fit, May photos (scale of the 440 mm frame)'); a.plot(1.055*np.r_[0,kn,L],1.055*np.r_[0,2*R,3.2],'k--',lw=1,label='same shape x 1.055 = July photos')
a.plot(*P(cf,5),color='C3',label='drawn wrap (0.9 mm), put 5 mm above the tip'); a.plot(*P(al,5.9),color='C2',label='drawn liner')
a.set(xlabel='distance from the nose tip (mm)',ylabel='outside diameter (mm)',ylim=(0,30),xlim=(-2,104)); a.legend(fontsize=7.5,loc='lower center'); a.grid(alpha=.3); f.tight_layout(); f.savefig('../fig_profile_may.png',dpi=150)
