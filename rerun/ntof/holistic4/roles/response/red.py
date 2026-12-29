"""red.py RUN MAXENT -- amplitude histograms of the plastics of one n_TOF run, by minute-long block of wall-clock time (scan steps are chosen later), time after the flash and bar.
amp = pulse-shape fit, amp_0 = highest sample; 400 log bins 5-3000 mV. Also (coarse) fwhm and amp/amp_0 against amp. Bunches > 1e11 p, complete. -> red_<run>.npz"""
import sys; A=sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); r=int(A[1]); MX=int(A[2]); T0=time.time()
p=url(r)[0]; x=XF('root://eospublic.cern.ch/'+p); f=uproot.open(x); ix=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); pk=f['PKUP'].arrays(['BunchNumber','psTime'],library='np')
I=dict(zip(ix['BunchNumber'],ix['PulseIntensity'])); TS={}
for b,t in zip(pk['BunchNumber'],pk['psTime']):
    if t>1e17: TS[b]=t/1e9
TE=np.array([.3,1,2,4,7,11,15,19.5]); AE=np.r_[0,np.geomspace(5,3000,401)]; AC=np.r_[0,np.geomspace(5,3000,41)]; t00=min(TS.values()); nbl=int((max(TS.values())-t00)//30)+1; sc={}
d=f['DAQsettings'].arrays(['detectorName','detectorNumber','fullScalemV'],library='np'); FS={(n[3],int(k)):s/65536 for n,k,s in zip(d['detectorName'],d['detectorNumber'],d['fullScalemV']) if n.startswith('PSS')}
O=dict(TE=TE,AE=AE,AC=AC,t00=t00); LT=len(A)>3; BR=['BunchNumber','detn','tof','tflash','amp']+([] if LT else ['amp_0','fwhm']); nb=0
for a in 'ABCD':
    t=f['PSS'+a]; n=t.num_entries; H=np.zeros((2,2,nbl,len(TE)-1,len(AE)-1),'f4'); Q=np.zeros(nbl); W=np.zeros((2,len(AC)-1,60),'f4'); G=np.zeros((2,len(AC)-1,80),'f4'); seen=set(); lastb=None; mtf={}
    for s in range(0,min(n,MX),5000000):
        e=min(s+5000000,n,MX); L=[]
        for b in BR:
            X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); L+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
        nb+=sum(v[1] for v in L); x.pre(L); d=t.arrays(BR,library='np',entry_start=s,entry_stop=e); B=d['BunchNumber']; u,inv=np.unique(B,return_inverse=True)
        o=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[o],np.arange(len(u)+1))
        for i,b in enumerate(u):
            if b not in mtf: mtf[b]=np.median(d['tflash'][o[st[i]:st[i+1]]])
        mf=np.array([mtf[b] for b in u]); ok=np.array([I.get(b,0)>1e11 and b in TS for b in u]); bl=np.array([int((TS.get(b,t00)-t00)//30) for b in u])
        for b,g,k in zip(u,ok,bl):
            if g and b not in seen: Q[k]+=I[b]/7e12; seen.add(b)
        ms=(d['tof']-mf[inv])/1e6; m=ok[inv]&(ms>TE[0])&(ms<TE[-1]); ti=np.digitize(ms[m],TE)-1; bi=bl[inv][m]; dn=d['detn'][m].astype(int)-1; S=np.array([FS[a,1],FS[a,2]])[dn]; am=d['amp'][m]*S; a0=am if LT else d['amp_0'][m]*S
        for iv,v in enumerate((am,a0)):
            k=np.digitize(v,AE)-1; g=(k<len(AE)-1)&(k>=0); H[iv]+=np.bincount(np.ravel_multi_index((dn[g],bi[g],ti[g],k[g]),H.shape[1:]),minlength=H[iv].size).reshape(H.shape[1:])
        if LT: d['fwhm']=np.zeros(len(B))
        k=np.digitize(am,AC)-1; g=(k<len(AC)-1)&(ti>0)
        for dd in(0,1): h=g&(dn==dd); W[dd]+=np.histogram2d(k[h],d['fwhm'][m][h],bins=(np.arange(len(AC)),np.linspace(0,60,61)))[0]; G[dd]+=np.histogram2d(k[h],(am/np.maximum(a0,1e-3))[h],bins=(np.arange(len(AC)),np.linspace(.8,1.2,81)))[0]
        print(r,a,e,n,f'{nb/1e9:.2f} GB {time.time()-T0:.0f}s',flush=True)
    for dd in(0,1): b=f'{a}{dd+1}'; O['H_'+b]=H[0,dd]; O['H0_'+b]=H[1,dd]; O['W_'+b]=W[dd]; O['G_'+b]=G[dd]
    O['Q_'+a]=Q
np.savez_compressed(f'red_{r}.npz',**O); print('done',r)
