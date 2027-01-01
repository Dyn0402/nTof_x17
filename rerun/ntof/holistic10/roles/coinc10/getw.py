"""getw.py RUN MAXBUNCH -- pulse lists of walls (fam 1, > 4 mV per end), plastics (0, > 4 mV), liquids (2, > 4 mV); .8-20.3 ms and 40-79 ms after the flash -> $B/w_<run>.npz (bunch, tof, arm, det, fam, mV; bunches with protons)"""
import sys; A=sys.argv; r,MB=int(A[1]),int(A[2]); exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); T0=time.time(); B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'
x=XF('root://eospublic.cern.ch/'+url(r)[0]); f=uproot.open(x); ix=f['index']; I=dict(zip(ix['BunchNumber'].array(library='np'),ix['PulseIntensity'].array(library='np'))); ub=np.array(sorted(I)); lim=ub[min(MB,len(ub)-1)] if MB<len(ub) else ub[-1]+1; O=[]; br=['BunchNumber','detn','tof','tflash','amp']
for fm,fam in enumerate(('PSS','WAL','LIQ')):
    for ia,a in enumerate('ABCD'):
        if fam+a not in f or not f[fam+a].num_entries: print('no',fam+a); continue
        t=f[fam+a]; n=t.num_entries
        for s in range(0,n,4000000):
            e=min(s+4000000,n); R=[]
            for b in br:
                X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
            x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); mv=d['amp']*.0306; tf=d['tflash']; m=np.median(tf[tf>0]) if (tf>0).any() else 11600.; u=d['tof']-m; k=(mv>4)&((u>8e5)&(u<2.03e7)|(u>4e7)&(u<7.9e7))&(d['BunchNumber']<lim)
            O.append(np.rec.fromarrays([np.full(k.sum(),fm,'i1'),np.full(k.sum(),ia,'i1'),d['detn'][k].astype('i1'),d['BunchNumber'][k].astype('i4'),d['tof'][k].astype('f8'),u[k].astype('f8'),mv[k].astype('f4')],names='fam,arm,det,bunch,tof,t,mV'))
            if d['BunchNumber'].min()>=lim: break
        print(r,fam,a,n,sum(map(len,O)),f'{time.time()-T0:.0f}s',flush=True)
O=np.concatenate(O); b=np.array([(k,v) for k,v in I.items() if v>1e11 and k<lim]); np.savez(B+f'w_{r}.npz',P=O,bunches=b); print(r,'kept',len(O),'bunches',len(b),'Q',b[:,1].sum()/7e12)
