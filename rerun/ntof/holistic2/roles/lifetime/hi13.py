"""hi13.py -- where does the extra rate above 13 MeV in beam windows come from? by run, bar, class, time, control; and the same bars in windows without protons of beam runs -> hi13.csv"""
from fit import *; import glob
d=data(); EE=d.EE; run=d.R.run.values; hi=EE[:-1]>=13; nb=d.R[['nb0','nb1']].values; off=d.O[:,:,hi].sum((0,2))/d.Toff
k=(d.TE[:-1]>=45); L=.034
H=d.H[:,:,hi][:,:,:,k].sum((2,3))  # run,bar,ctl,cls
print('bars, beam 45-79 ms / beam-off: ctl0, ctl1; parasitic, dedicated')
for b in range(8): print('ABCD'[b//2]+str(b%2+1),'off %.3f Hz'%off[b],[f'{H[:,b,c,l].sum()/nb[:,l].sum()/L/off[b]:.3f}' for c in(0,1) for l in(0,1)])
per=[(224540,224563),(224564,224587),(224598,224636),(224640,224703)]
print('by period, per bar (45-79)'); 
for a,z in per: s=(run>=a)&(run<=z); print(a,z,s.sum(),[f'{H[s,b,0].sum()/nb[s].sum()/L/off[b]:.2f}' for b in range(8)],'+-%.2f'%(1/np.sqrt(H[s,:,0].sum()/8)))
print('C1 per run',[(int(r),round(H[i,4,0].sum()/nb[i].sum()/L/off[4],2)) for i,r in enumerate(run)])
oo=d.O[:,:,hi].sum(2)/(d.OR[:,1]*.08)[:,None]; print('beam-off per run C1',np.c_[d.OR[:,0],oo[:,4].round(2)].tolist()); print('all bars per off run',oo.sum(1).round(2))
# windows without protons of beam runs, per bar; time split
n=np.zeros((8,3));T=0; q=np.zeros((8,2))
for f in sorted(glob.glob('ev/2*.npz')):
    r=int(f[3:9]); z=np.load(f)
    if 'T' not in z.files or 'Z' not in z.files or not len(z['ZB']): continue
    Z=z['Z']; cnt=np.bincount(np.searchsorted(z['ZB'],Z['b']),minlength=len(z['ZB'])); ok=cnt<=12; T+=ok.sum()*.08; Z=Z[ok[np.searchsorted(z['ZB'],Z['b'])]]; b=Z['a']*2+Z['bar']
    for i in range(8): e=Z['E'][b==i]; n[i]+=[((e>=3.3)&(e<7.5)).sum(),((e>=8.5)&(e<13)).sum(),(e>=13).sum()]
E3=[(EE[:-1]>=3.29)&(EE[1:]<=7.51),(EE[:-1]>=8.49)&(EE[1:]<=13.01),hi]; o3=np.stack([d.O[:,:,e].sum((0,2))/d.Toff for e in E3],1)
print('windows without protons, live s',round(T,1)); print('ratio to beam-off L,H,>13'); 
for i in range(8): print('ABCD'[i//2]+str(i%2+1),(n[i]/T/o3[i]).round(2),'+-',(np.sqrt(n[i])/T/o3[i]).round(2))
print('all',(n.sum(0)/T/o3.sum(0)).round(3),'+-',(np.sqrt(n.sum(0))/T/o3.sum(0)).round(3))
