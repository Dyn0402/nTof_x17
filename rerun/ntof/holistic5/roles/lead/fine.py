"""lx_fine.py RUN MAXENTRIES OUTDIR -- (lxplus) fine time histograms of all singles. Per tree and channel: (pulse class, log t 1000 bins/decade 2 us-100 ms, log amp 16 bins).
t = tof - tflash of the tree (bunch median repair if off by > 200 ns)."""
import sys,json
_a=sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic5/lead/xio.py').read()); r=int(_a[1]); NM=int(_a[2]); out=_a[3]; fn=f'{out}/f_{r}.npz'
if os.path.exists(fn): sys.exit()
T0=time.time(); files=url(r); TE=10**(np.arange(0,4701)/1000.)*2e3; AE=np.geomspace(1.5,3000,17); mV=.0306; H={}; M={}; TF={}; prot=np.zeros(2); nb=np.zeros(2,int)
info=[]
for fl in files:
    xf=XF('root://eospublic.cern.ch/'+fl); f=uproot.open(xf)
    if not info: info=[k for k in f.keys()]
    ib=f['index']; B=ib['BunchNumber'].array(library='np'); PI=ib['PulseIntensity'].array(library='np'); qd=dict(zip(B,PI))
    for q in PI:
        c=int(q>5.5e12); prot[c]+=q; nb[c]+=1
    names=sorted({k.split(';')[0] for k in f.keys()})
    for tr in names:
        if tr[:3] not in('WAL','PSS','LIQ'): continue
        t=f[tr]; n=t.num_entries
        if not n: continue
        br=['BunchNumber','detn','tof','tflash','amp']
        done=0
        for s in range(0,n if NM<=0 else min(n,NM),6000000):
            e=min(s+6000000,n); R=[]
            for b in br:
                X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
            xf.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); tf=d['tflash']; m=np.median(tf[tf>0]) if (tf>0).any() else 11600.
            TF.setdefault(tr,[]).append((m,np.mean(np.abs(tf-m)<200)))
            tt=d['tof']-np.where(np.abs(tf-m)<200,tf,m); a=np.clip(d['amp']*mV,1.51,2999); it=np.searchsorted(TE,tt,'right')-1; ia=np.searchsorted(AE,a,'right')-1
            hi=(np.array([qd.get(b,0) for b in np.unique(d['BunchNumber'])])>5.5e12)[np.unique(d['BunchNumber'],return_inverse=True)[1]].astype(int)
            ok=(it>=0)&(it<len(TE)-1)
            for dn in np.unique(d['detn']):
                q=ok&(d['detn']==dn); h=np.bincount((hi[q]*(len(TE)-1)+it[q])*16+ia[q],minlength=2*(len(TE)-1)*16).reshape(2,len(TE)-1,16).astype('f4')
                k=f'{tr}_{dn}'; H[k]=H.get(k,0)+h
np.savez_compressed(fn[:-4]+'.tmp.npz',TE=TE,AE=AE,prot=prot,nb=nb,tf=json.dumps({k:[list(map(float,x)) for x in v] for k,v in TF.items()}),files=np.array(files),keys=np.array(info),**{'H_'+k:v for k,v in H.items()}); os.rename(fn[:-4]+'.tmp.npz',fn)
print(r,files[0],len(files),nb,f'{prot.sum():.3g} {time.time()-T0:.0f}s',flush=True)
