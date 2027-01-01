"""fetch.py RUN NEARLY NLATE -- own pulse lists: bars (ch 0-7) and wall groups (ch 8-23, both ends within 30 ns), energies from scint_cal(run or period).
early .9-20.5 ms for the first NEARLY bunches with beam, late 25-79.5 ms for NLATE; beam-off runs: everything. -> run/p_<run>.npz key(bunch*1e9+tof), t ms, ch, E ; bunches, Q"""
import sys; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); import numpy as np
from ntof_calorimetry import scint_cal as sc
r,NE,NL=map(int,sys.argv[1:4]); per='beamoff' if r in sc.BEAMOFF else sc.period_of(r); off=per=='beamoff'; U=url(r); T0=time.time(); OUT=[]; BN=[]
def cut(d,u,lE,lL):
    if off: return (d['tof']>0)&(d['tof']<8.2e7)
    b=d['BunchNumber']; return ((u>9e5)&(u<2.05e7)&(b<lE))|((u>2.5e7)&(u<7.95e7)&(b<lL))
for iu,uu in enumerate(U if off else U[:1]):
    x=XF('root://eospublic.cern.ch/'+uu); f=uproot.open(x); ix=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); b,p=ix['BunchNumber'],ix['PulseIntensity']; good=np.sort(b[p>1e11]) if not off else np.sort(b); lE=good[min(NE,len(good)-1)]; lL=good[min(NL,len(good)-1)] if not off else good[-1]+1
    for k,v in zip(b,p): BN.append((k,v))
    for fam in('PSS','WAL'):
        for ia,a in enumerate('ABCD'):
            t=f[fam+a]; n=t.num_entries; L=[]; br=['BunchNumber','detn','tof','tflash','amp']
            for s in range(0,n,4000000):
                e=min(s+4000000,n); R=[]
                for c in br:
                    X=t[c]; of=np.asarray(X.entry_offsets); j0=np.searchsorted(of,s,'right')-1; j1=np.searchsorted(of,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
                x.pre(R); d=t.arrays(br,library='np',entry_start=s,entry_stop=e); mv=d['amp']*.0306; tf=d['tflash']; u=d['tof']-(0 if off else (np.median(tf[tf>0]) if (tf>0).any() else 11600.)); k=(mv>4)&cut(d,u,lE,lL)&np.isin(d['BunchNumber'],good); L.append((d['detn'][k].astype(int),d['BunchNumber'][k]*1e9+d['tof'][k],u[k]/1e6,mv[k]))
                if not off and d['BunchNumber'].min()>=max(lE,lL): break
            dn,ky,tt,mv=[np.concatenate(q) for q in zip(*L)]
            if fam=='PSS':
                for q in(1,2): m=dn==q; OUT.append((ky[m],tt[m],np.full(m.sum(),ia*2+q-1,'i1'),sc.plastic_MeV(mv[m],a+str(q),period=per)[0]))
            else:
                for g in range(4):
                    m=dn==2*g+1; v=dn==2*g+2
                    if m.sum()<10 or v.sum()<10: continue
                    o=np.argsort(ky[m]); ku,tu,mu=ky[m][o],tt[m][o],mv[m][o]; o=np.argsort(ky[v]); kv,m2=ky[v][o],mv[v][o]; j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=np.abs(kv[j]-ku)<30; OUT.append((.5*(ku+kv[j])[ok],tu[ok],np.full(ok.sum(),8+ia*4+g,'i1'),sc.wall_MeV((mu+m2[j])[ok],a+str(g+1))[0]))
            print(r,iu,fam+a,len(dn),f'{time.time()-T0:.0f}s',flush=True)
K,T,C,E=[np.concatenate(q) for q in zip(*OUT)]; o=np.argsort(K,kind='stable'); BN=np.array(BN); QE=BN[(BN[:,1]>1e11)&(BN[:,0]<lE),1].sum()/7e12; QL=BN[(BN[:,1]>1e11)&(BN[:,0]<lL),1].sum()/7e12; nL=((BN[:,1]>1e11)&(BN[:,0]<lL)).sum() if not off else len(BN)
np.savez(f'run/p_{r}.npz',K=K[o],T=T[o].astype('f4'),C=C[o],E=E[o].astype('f4'),QE=QE,QL=QL,nL=nL); print(r,per,'kept',len(K),'QE',QE,'QL',QL,'bunches late',nL)
