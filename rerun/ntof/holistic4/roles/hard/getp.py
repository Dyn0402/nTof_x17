"""getp.py RUN MAXENT -- pulse list of the n_TOF tree: plastics, liquids above a cut, 0.8-20.3 ms: family, det, bunch, tof-tflash_median, amp mV. walls not read. -> p_<run>.npz"""
import sys; sys.argv,A=['x'],sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); r=int(A[1]); MX=int(A[2]); T0=time.time()
p=url(r)[0]; x=XF('root://eospublic.cern.ch/'+p); f=uproot.open(x); ix=f['index']; I=dict(zip(ix['BunchNumber'].array(library='np'),ix['PulseIntensity'].array(library='np'))); O=[]; B=set(); lim=1e9
for fam in('PSS','LIQ'):
    for ia,a in enumerate('ABCD'):
        if fam+a not in f: print('no',fam+a); continue
        t=f[fam+a]; n=t.num_entries; br=['BunchNumber','detn','tof','tflash','amp']; ub=t['BunchNumber']
        for s in range(0,n,6000000):
            e=min(s+6000000,n); R=[]
            for b in br:
                X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
            x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); amp=d['amp']*.0306; m=np.median(d['tflash']); k=(amp>(8 if fam=='PSS' else 4))&(d['tof']-m>8e5)&(d['tof']-m<2.03e7)
            O.append(np.rec.fromarrays([np.full(k.sum(),fam=='LIQ','i1'),np.full(k.sum(),ia,'i1'),d['detn'][k].astype('i1'),d['BunchNumber'][k].astype('i4'),d['tof'][k].astype('f8'),d['tflash'][k].astype('f4'),amp[k].astype('f4')],names='liq,arm,det,bunch,tof,tf,mV'))
            if e>=MX: lim=min(lim,d['BunchNumber'].max()); break
        print(r,fam,a,n,sum(map(len,O)),f'{time.time()-T0:.0f}s',flush=True)
O=np.concatenate(O); O=O[O['bunch']<lim]; b=np.array([(k,v) for k,v in I.items() if v>1e11 and k<lim]); np.savez_compressed(f'p_{r}.npz',P=O,bunches=b); print(r,'kept',len(O),'bunches',len(b),'Q',b[:,1].sum()/7e12)
