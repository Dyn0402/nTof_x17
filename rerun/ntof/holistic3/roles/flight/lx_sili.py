"""lx_sili.py OUT R0 R1 -- (lxplus) silicon monitor over the campaign: (pulse class, detn, log t 1000 bins/decade from 2 us, 60 linear amplitude bins of 500 ch), per run summed into 6 groups"""
import sys,glob
_a=sys.argv; exec(open('/tmp/dneff_flight/xio.py').read()); TE=10**(np.arange(0,4001)/1000.)*2e3; H=np.zeros((2,6,8,4000,40),'f4'); N=np.zeros((6,3)); T0=time.time(); used=[]
R0,R1=int(_a[2]),int(_a[3])
for r in range(R0,R1+1):
    try:
        for fl in url(r):
            xf=XF('root://eospublic.cern.ch/'+fl); f=uproot.open(xf)
            if 'SILI' not in f: continue
            ib=f['index']; B=ib['BunchNumber'].array(library='np'); PI=ib['PulseIntensity'].array(library='np'); s=np.argsort(B); B=B[s]; PI=PI[s]
            if PI.max()<1e11: continue
            g=min(5,(r-R0)*6//(R1-R0+1)); N[g]+=[(PI>5.5e12).sum(),((PI>1e11)&(PI<=5.5e12)).sum(),PI.sum()]
            t=f['SILI']; br=['BunchNumber','detn','tof','tflash','amp']
            for s in range(0,t.num_entries,6000000):
                e=min(s+6000000,t.num_entries); R=[]
                for b in br:
                    X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
                xf.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); tf=d['tflash']; m=np.median(tf[tf>0]); tt=d['tof']-np.where(np.abs(tf-m)<200,tf,m)
                it=np.searchsorted(TE,tt,'right')-1; p=PI[np.clip(np.searchsorted(B,d['BunchNumber']),0,len(B)-1)]; q=(it>=0)&(it<4000)&(p>1e11); ia=np.clip(d['amp'][q]/500,0,39).astype(int); dn=np.clip(d['detn'][q],0,7).astype(int)
                np.add.at(H,((p[q]>5.5e12).astype(int),g,dn,it[q],ia),1)
        used.append(r); print(r,round(time.time()-T0),H.sum(),round(float(m)),flush=True)
        if len(used)%10==0: np.savez_compressed(_a[1],H=H,N=N,TE=TE,used=np.array(used))
    except Exception as ex: print(r,'FAIL',repr(ex)[:100],flush=True)
np.savez_compressed(_a[1],H=H,N=N,TE=TE,used=np.array(used)); print('ALL DONE',flush=True)
