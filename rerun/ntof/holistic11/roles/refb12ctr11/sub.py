"""sub.py -- claim 3: 12B pulses of 3-7 MeV, 1.008-20 ms, eight bars, per 7e12 protons: what obs.py removed, and what production's classes times the target ratios give. Same for the three time windows."""
import numpy as np,contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('high.py').read().split('O=[]')[0])
z=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz',allow_pickle=True); L=[str(x) for x in z['LAB']]; b=z['B12']; i,j=L.index('P3-5'),L.index('P5-7'); dl=lambda a,c:29.14*(np.exp(-a/29.14)-np.exp(-c/29.14))
print('obs.py: 12B 3-7 per pulse, 1.008-20 ms, production scale',(b[i]+b[j])*dl(1.008,20),' x .154',.154*(b[i]+b[j])*dl(1.008,20),' x .314',.314*(b[i]+b[j])*dl(1.008,20),' x .9',.9*(b[i]+b[j])*dl(1.008,20))
N={c:rate('prod',42,79,3,7,cls=c) for c in('no','wall')}; n,w=[N[c][0]/ex(42,79) for c in('no','wall')]; print('production atoms-normalised pulses 3-7: no wall',n,'wall',w,'sum',n+w)
for t0,t1 in((1.008,20),(1.008,3.6),(3.6,7),(7,20)):
    f=ex(t0,t1); print((t0,t1),'production: no wall %.2f wall %.2f'%(n*f,w*f),'| none',' '.join(f'x={x}: {x*n*f+.15*w*f:.1f}' for x in(.65,.75,.9,1.05,1.3)),'| B4C',' '.join(f'x={x}: {x*n*f+.32*w*f:.1f}' for x in(.7,.8,.9,1.05,1.2)))
d={p:z['d_'+p].sum(0)[[i,j]].sum() for p in('none','B4C','3He')}; print('d_',d)
