import sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from ll import *
tag=sys.argv[1]; J=pd.read_csv(H+f'joint_{tag}.csv').set_index('bar'); fg,ax=plt.subplots(4,8,figsize=(26,13))
for i,b in enumerate(BARS):
    z=np.load(H+f'red/pull_{tag}_{b}.npz')
    for j,s in enumerate(('cs','y','h','b12')):
        if s+'_0' not in z: continue
        e,y,v,m=[z[f'{s}_{q}'] for q in range(4)]; w=np.diff(e); c=inv(np.sqrt(e[1:]*e[:-1]),J.k[b],J.c[b]); a=ax[j,i]; a.errorbar(c,y/w,v/w,fmt='.',ms=3); a.plot(c,m/w); a.set(yscale='log',title=f'{b} {s} x {J["x_"+s][b]:.1f}'); t=a.twinx(); t.plot(c,(y/m-1),color='r',lw=.7); t.set_ylim(-.5,.5)
fg.tight_layout(); fg.savefig('/tmp/j.png',dpi=48)
