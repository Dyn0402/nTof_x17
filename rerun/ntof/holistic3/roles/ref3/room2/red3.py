"""red3.py RUN MAXENT -- own reduction of the plastics of one official n_TOF file: counts per bar, time (100 bins per decade from 0.1 ms), amplitude [mV]; separations of pulses in one bar; amplitude/area against time; time zero.
Beam pulses with PulseIntensity > 1e11. Only complete bunches (last one read is dropped)."""
import sys; r=int(sys.argv[1]); MX=int(sys.argv[2]); sys.argv=['x']; exec(open('../flight/xio.py').read())
p=url(r)[0]; x=XF('root://eospublic.cern.ch/'+p); f=uproot.open(x); T0=time.time(); ix=f['index']; I=dict(zip(ix['BunchNumber'].array(library='np'),ix['PulseIntensity'].array(library='np')))
TE=np.logspace(-1,2,301); AE=np.r_[0,np.geomspace(5,3000,400)]; O={}; 
for a in 'ABCD':
    t=f['PSS'+a]; n=min(t.num_entries,MX); br=['BunchNumber','detn','tof','tflash','amp','area']; C={b:[] for b in br}
    for s in range(0,n,6000000):
        e=min(s+6000000,n); R=[]
        for b in br:
            X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
        x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e)
        for b in br: C[b].append(d[b].astype('f8' if b in('tof','tflash') else 'f4' if b in('amp','area') else 'i4'))
    C={b:np.concatenate(v) for b,v in C.items()}; B=C['BunchNumber']; last=B[-1] if n<t.num_entries else -1; ub=np.unique(B); good=np.array([b for b in ub if I.get(b,0)>1e11 and b!=last]); q=sum(I[b] for b in good)/7e12
    u,inv=np.unique(B,return_inverse=True); o=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[o],np.arange(len(u)+1)); mf=np.array([np.median(C['tflash'][o[i:j]]) for i,j in zip(st[:-1],st[1:])]); tt=C['tof']-mf[inv]; k=np.isin(B,good); amp=C['amp']*.0306
    O[f'Q_{a}']=q; O[f'nb_{a}']=len(good); O[f'tf_{a}']=np.percentile(mf[np.isin(u,good)],[1,50,99]); O[f'nent_{a}']=[n,t.num_entries]
    for dn in (1,2):
        m=k&(C['detn']==dn); h=np.histogram2d(tt[m]/1e6,amp[m],bins=(TE,AE))[0]; O[f'H_{a}{dn}']=h.astype('f4')
        g=m&(tt>9e5); i=np.flatnonzero(g); i=i[np.lexsort((tt[i],B[i]))]; dt=np.diff(tt[i]); same=B[i][1:]==B[i][:-1]; sl=np.digitize(tt[i][1:]/1e6,[1,3,8,20,60])
        O[f'D_{a}{dn}']=np.stack([np.histogram(dt[same&(sl==w)],np.arange(0,2001,10))[0] for w in (1,2,3,4)])
        ra=amp/np.maximum(C['area'],1e-6); O[f'S_{a}{dn}']=np.array([np.median(ra[m&(tt>lo*1e6)&(tt<hi*1e6)&(amp>40)&(amp<200)]) for lo,hi in ((1,1.5),(1.5,2),(2,3),(3,5),(5,10),(10,20),(30,75))])
    print(r,a,n,t.num_entries,'bunches',len(good),'Q',round(q,1),'tflash',O[f'tf_{a}'].round(1),f'{time.time()-T0:.0f}s',flush=True)
np.savez_compressed(f'room2/r_{r}.npz',TE=TE,AE=AE,path=p,**O)
