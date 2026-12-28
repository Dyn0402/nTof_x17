"""red.py RUN TREE -- own reduction: singles of one tree from the official file. t = tof - tflash (mode of tflash per bunch); histogram 0.5 us .. 100 ms, 2000 bins/decade, x 8 amplitude classes; pulse class dedicated/parasitic."""
import sys; r=int(sys.argv[1]); tr=sys.argv[2]; sys.argv=['x']
exec(open('../flight/xio.py').read())
f=uproot.open(XF('root://eospublic.cern.ch/'+url(r)[0])); xf=f.file.source if False else None
x=XF('root://eospublic.cern.ch/'+url(r)[0]); f=uproot.open(x); t=f[tr]; n=t.num_entries; nb=2000
TE=10**(np.arange(0,int(5.3*nb)+1)/nb)*500.; AE=np.array([0,3,6,12,25,50,100,300,1e9]); H=np.zeros((len(TE)-1,8)); br=['BunchNumber','tof','tflash','amp']; tfl={}
T0=time.time()
for s in range(0,n,5000000):
    e=min(s+5000000,n); R=[]
    for b in br:
        X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
    x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); tf=d['tflash']; B=d['BunchNumber']; ub,inv=np.unique(B,return_inverse=True); o=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[o],np.arange(len(ub)+1)); med=np.array([np.median(tf[o[a:b]]) for a,b in zip(st[:-1],st[1:])])
    for u,m in zip(ub,med): tfl[int(u)]=float(m)
    tt=d['tof']-med[inv]; it=np.searchsorted(TE,tt,'right')-1; ia=np.searchsorted(AE,d['amp']*.0306,'right')-1; ok=(it>=0)&(it<len(TE)-1)
    H+=np.bincount(it[ok]*8+ia[ok],minlength=H.size).reshape(H.shape)
np.savez_compressed(f'h_{r}_{tr}.npz',H=H,TE=TE,AE=AE,tf=np.array(list(tfl.values())),P=f['index']['PulseIntensity'].array(library='np')); v=np.array(list(tfl.values())); print(r,tr,n,len(tfl),'tflash',np.percentile(v,[1,16,50,84,99]).round(1),f'{time.time()-T0:.0f}s')
