"""fl.py -- own monitor: 478 keV window (.2-.3 MeV) of the B4C run minus the run without target (x1) or minus side-band, per beam neutron of the flux file, against time. Good bars."""
import io,os
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
m=mnew(); TM=np.array([3.6,5,7,9,11,14,17,19.95]); from ear2_beam import flux; n,E=flux.per_pulse(); C=np.r_[0,np.cumsum(n)]; e=lambda t:(72.2985*19.66/(t*1e3))**2; nb=np.array([np.interp(np.log(e(a)),np.log(E),C)-np.interp(np.log(e(b)),np.log(E),C) for a,b in zip(TM[:-1],TM[1:])]); print('flux file from',E[0],'eV; neutrons',nb.round(-2))
def raw(per,b,W):
    N=np.zeros(len(TM)-1);Q=0
    for r in RUN[per]: z=np.load(H3+f'ref3/room2/r_{r}.npz'); ed=m(np.array(W,float),b,per); c=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.diff(np.array([np.interp(np.log(TM),np.log(z['TE']),c[:,k]) for k in range(400)]).T,axis=0); N+=[np.diff(np.interp(ed,z['AE'],np.r_[0,np.cumsum(k)]))[0] for k in h]; Q+=float(z['Q_'+b[0]])
    return N/Q
for nm,f in(('B4C - none',lambda b:raw('B4C',b,(.2,.3))-raw('none',b,(.2,.3))),('B4C - 1.5 side',lambda b:raw('B4C',b,(.2,.3))-1.5*raw('B4C',b,(.42,.6)))):
    y=np.array([f(b)/nb for b in('A1','A2','B2','C1','D1')]); y/=y[:,1:3].mean(1)[:,None]; print(nm,'mean',y.mean(0).round(3),'rms',y.std(0).round(3))
for p in('none','3He'): y=sum(raw(p,b,(1,2.5)) for b in BARS); print(p,'low pulses per 1e5 beam n',(y/nb*1e5).round(1))
# Geant4 same per beam neutron, split
for p in PERS:
    x=X[p]; h=((x['p']>1)&(x['p']<2.5)).sum(1); dl=x['ms']-72.2985*19.5/np.sqrt(x['E0'])*1e-3
    for c,k in(('dir',dl<=1),('wand',dl>1)): print(p,c,(np.histogram(x['ms'][k],TM,weights=(h*x['w'])[k])[0]/nb*1e5).round(1))
    d=Z[f'D_{p}_0'][:,:,0:6].sum((0,2)); nn=np.array([np.interp(np.log(e(a)),np.log(E),C)-np.interp(np.log(e(b)),np.log(E),C) for a,b in zip(T[:-1],T[1:])]); print(p,'data(cube)',(d/nn*1e5).round(1)[3:])
