import re,numpy as np,matplotlib.pyplot as plt
f,ax=plt.subplots(1,2,figsize=(10,4.3))
for l in open('pillar_angles.txt'):
    a,h=l.split()[:2]; v=np.array([[float(z) for z in m] for m in re.findall(r'(\d+):([\d.]+)/([\d.]+)',l)]); s='-' if h=='even' else '--'; c={'A':'C0','C':'C1','D':'C2'}[a]
    for i,b in enumerate(ax): b.plot(v[:,0],v[:,i+1],s+'o',ms=3,color=c,label=f'{a}, {h} half')
for b,t in zip(ax,('rate','mean log charge')):
    for z in (0,60,120): b.axvline(z,color='.8',zorder=0)
    b.set_xlabel('direction of the wave vector in the strip plane [deg]'); b.set_ylabel(f'amplitude of the modulation of the {t} [%]')
ax[0].axhline(.42,color='k',ls=':',label='expected from statistics'); ax[0].legend(fontsize=8); f.tight_layout(); f.savefig('fig_pillars.png',dpi=110)
