"""stream.py -- production run 224570, plastics > 8 mV, 1-79.4 ms, with bunch: histogram [bar, ded, fine time, energy window] using the tube law. First NE entries per arm."""
import sys; NE=int(sys.argv[1]); RUNR=int(sys.argv[2]); sys.argv=['x']; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
import os; os.chdir("/media/ucla/work/ntof_pass2/holistic4/response"); import resp as RP; os.chdir("/media/ucla/work/ntof_pass2/holistic5/ref5a"); p=url(RUNR)[0]; x=XF('root://eospublic.cern.ch/'+p); f=uproot.open(x); ix=f['index']; I=dict(zip(ix['BunchNumber'].array(library='np'),ix['PulseIntensity'].array(library='np'))); T0=time.time()
TE=np.r_[1.0079,2,3.6,5,7,9,11,14,17,20,22.5,25,27.5,30,33,36,40,44,48,52,56,60,65,70,75,79.4]; WE=[1,1.75,2.5,3,5,7,14]; O={'TE':TE,'WE':WE}
for a in 'ABCD':
    t=f['PSS'+a]; n=min(t.num_entries,NE); br=['BunchNumber','detn','tof','tflash','amp']; H=np.zeros((2,2,len(TE)-1,len(WE)-1)); seen={}; last=None
    for s in range(0,n,5000000):
        e=min(s+5000000,n); R=[]
        for b in br:
            X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
        x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); B=d['BunchNumber']; q=np.array([I.get(k,0) for k in range(B.max()+1)]); tt=(d['tof']-np.median(d['tflash']))/1e6; mv=d['amp']*.0306; hi=(q[B]>5.5e12).astype(int); g=q[B]>1e11
        for k in np.unique(B): seen[k]=q[k]
        for dn in(1,2):
            ed=RP.mV(np.array(WE,float),f'{a}{dn}','prod'); m=g&(d['detn']==dn)
            for c in(0,1): H[dn-1,c]+=np.histogram2d(tt[m&(hi==c)],mv[m&(hi==c)],[TE,ed])[0]
    v=np.array([z for z in seen.values() if z>1e11]); O['H'+a]=H; O['Q'+a]=np.array([v[v<=5.5e12].sum()/7e12,v[v>5.5e12].sum()/7e12]); O['N'+a]=np.array([(v<=5.5e12).sum(),(v>5.5e12).sum()]); print(RUNR,a,n,t.num_entries,O['Q'+a],O['N'+a],f'{time.time()-T0:.0f}s',flush=True)
np.savez(f'st_{RUNR}.npz',**O)
