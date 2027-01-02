"""ext11.py RUN [MAXBUNCH] -- plastics from the official pulse trees, whole record: histograms (class, bar, fine time, mV), list of hard pulses (> 2.3 MeV), intervals between pulses -> e_<run>.npz"""
import sys; A=sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); from ntof_calorimetry import scint_cal as sc
r=int(A[1]); MB=int(A[2]) if len(A)>2 else 10**9; T0=time.time()
TF=10**(np.arange(0,64*5+1)/64.)*1e3        # ns, 1 us - 100 ms, 64 per decade (8 per bin)
MV=np.geomspace(4,1900,161); DTB=np.r_[0,10,20,30,40,50,60,80,100,150,200,300,500,1e3,1e4]; TC=10**(np.arange(0,41)/8.)*1e3
H=np.zeros((2,8,len(TF)-1,len(MV)-1)); HD=np.zeros((2,8,40,len(DTB)-1)); L=[]; BL={}; NP=np.zeros((2,8))
for fl in url(r):
    x=XF('root://eospublic.cern.ch/'+fl); f=uproot.open(x); ix=f['index']; I=dict(zip(ix['BunchNumber'].array(library='np').tolist(),ix['PulseIntensity'].array(library='np').tolist())); ub=np.array(sorted(k for k,v in I.items() if v>1e11))[:MB-len(BL)]
    if not len(ub): break
    lim=ub[-1]; seen=set(); qa=np.array([I[b] for b in ub]); cl=(qa>=6.5e12).astype(int); br=['BunchNumber','detn','tof','tflash','amp','area','fwhm','satuflag']
    for ia,a in enumerate('ABCD'):
        if 'PSS'+a not in f: print('no',a); continue
        t=f['PSS'+a]; n=t.num_entries; s=0
        while s<n:
            e=min(s+3000000,n); Rg=[]
            for b in br:
                X=t[b]; off=np.asarray(X.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); Rg+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
            x.pre(Rg); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); tf=d['tflash']; u_=d['tof']>0; m=np.median(tf[(tf>11000)&(tf<12500)]); tt=d['tof']-np.where(np.abs(tf-m)<200,tf,m); mv=d['amp']*.0306
            ib=np.clip(np.searchsorted(ub,d['BunchNumber']),0,len(ub)-1); ok=(ub[ib]==d['BunchNumber'])&(mv>4)&(tt>1e3); seen|=set(np.unique(d['BunchNumber']).tolist())
            for k in(1,2):
                q=np.flatnonzero(ok&(d['detn']==k)); 
                if not len(q): continue
                key=ib[q]*1e9+tt[q]; o=np.argsort(key); q=q[o]; key=key[o]; c=cl[ib[q]]; i8=2*ia+k-1; ti=np.digitize(tt[q],TF)-1; mi=np.digitize(mv[q],MV)-1; g=(ti>=0)&(ti<len(TF)-1)&(mi>=0)&(mi<len(MV)-1); np.add.at(H,(c[g],i8,ti[g],mi[g]),1); NP[:,i8]+=np.bincount(c,minlength=2)
                dt=np.r_[1e9,np.diff(key)]; dn=np.r_[np.diff(key),1e9]; big=mv[q]>8; tc=np.digitize(tt[q],TC)-1; di=np.digitize(dt,DTB)-1; g=(tc>=0)&(tc<40)&(di<len(DTB)-1)&big; np.add.at(HD,(c[g],i8,tc[g],di[g]),1)
                h=mv[q]>float(sc.plastic_mV(2.3,a+str(k),run=r)); z=q[h]; L.append(np.rec.fromarrays([ib[z]+len(BL),np.full(len(z),i8),tt[z],mv[z],d['area'][z]*.0306,d['fwhm'][z],np.minimum(dt[h],1e9),np.minimum(dn[h],1e9),np.r_[0,mv[q]][np.flatnonzero(h)],d['satuflag'][z]],dtype=[('b','i4'),('bar','i1'),('t','f8'),('mV','f4'),('area','f4'),('fwhm','f4'),('dt','f4'),('dn','f4'),('pmV','f4'),('sat','i1')]))
            last=d['BunchNumber'][-1]; s=e
            if last>lim: break
        print(r,fl[-16:],a,n,f'{time.time()-T0:.0f}s',flush=True)
    miss=set(ub.tolist())-seen; print('bunches without any plastic pulse',len(miss)); n0=len(BL)
    for b,q in zip(ub,qa): BL[(fl,int(b))]=q if b not in miss else 0.
    if len(BL)>=MB: break
L=np.concatenate(L); np.savez_compressed(f'e_{r}.npz',H=H.astype('f4'),HD=HD.astype('f4'),L=L,Q=np.array(list(BL.values())),TF=TF,MV=MV,DTB=DTB,TC=TC,NP=NP); q=np.array(list(BL.values())); print(r,'done bunches',(q>0).sum(),'Q par %.1f ded %.1f'%(q[q<6.5e12].sum()/7e12,q[q>=6.5e12].sum()/7e12),'list',len(L),f'{time.time()-T0:.0f}s')
