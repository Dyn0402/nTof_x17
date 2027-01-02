"""fetch11.py RUN NBUNCH [T0ms] -- plastic pulses above 2 MeV later than T0 (default 2 ms) with what the walls and the other counters saw within +-40 ns, and the same 600 ns later (accidentals).
Energies: scint_cal (run -> period; walls: production table). own wall: both ends within 30 ns (gE, MeV of the largest group), or any single end (g1, mV). -> run/q_<run>.parquet, run/q_<run>.json (bunches, protons/7e12)
Times are raw tof inside a bunch (no flash time), so the error found by pwall (flash time per channel) cannot enter."""
import sys,json; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); import numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as sc
r,NB=int(sys.argv[1]),int(sys.argv[2]); T0=float(sys.argv[3]) if len(sys.argv)>3 else 2.; off=r in sc.BEAMOFF; per='beamoff' if off else sc.period_of(r); U=url(r); t00=time.time(); OPP=[2,3,0,1]; RES=[]; JB=[];JQ=0.;ND=0
for iu,uu in enumerate(U):
    if not off and len(JB)>=NB: break
    x=XF('root://eospublic.cern.ch/'+uu); f=uproot.open(x); ix=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); b,p=ix['BunchNumber'],ix['PulseIntensity']; good=np.sort(b if off else b[p>1e11]); pres=np.unique(f['PSSA']['BunchNumber'].array(library='np')) if len(U)>1 and not off else b; good=good[np.isin(good,pres)]; lim=good[NB-len(JB)] if not off and NB-len(JB)<len(good) else good[-1]+1
    s=(b<lim)&np.isin(b,good); JB+=list(b[s]); JQ+=p[s].sum()/7e12; ND+=int((p[s]>5e12).sum()); P={};WG={};W1={}; TM={}
    for fam in('PSS','WAL'):
        for ia,a in enumerate('ABCD'):
            t=f[fam+a]; n=t.num_entries; L=[]; br=['BunchNumber','detn','tof','tflash','amp']
            for st in range(0,n,4000000):
                e=min(st+4000000,n); R=[]
                for c in br:
                    X=t[c]; of=np.asarray(X.entry_offsets); j0=np.searchsorted(of,st,'right')-1; j1=np.searchsorted(of,e,'left'); R+=[(int(X.member('fBasketSeek')[j]),int(X.member('fBasketBytes')[j])) for j in range(j0,min(j1,X.member('fWriteBasket')))]
                x.pre(R); d=t.arrays(br,library='np',entry_start=st,entry_stop=e); mv=d['amp']*.0306; tf=d['tflash']; u=d['tof']-(0 if off else(np.median(tf[tf>0]) if(tf>0).any() else 11600.)); k=(mv>3)&(u>T0*1e6)&(d['BunchNumber']<lim)&np.isin(d['BunchNumber'],good)
                L.append((d['detn'][k].astype(int),d['BunchNumber'][k]*1e9+d['tof'][k],u[k]/1e6,mv[k]))
                if not off and d['BunchNumber'].min()>=lim: break
            dn,ky,tt,mv=[np.concatenate(q) for q in zip(*L)]
            if fam=='PSS':
                E=np.zeros(len(dn))
                for q in(1,2): m=dn==q; E[m]=sc.plastic_MeV(mv[m],a+str(q),period=per)[0]
                o=np.argsort(ky); P[ia]=(ky[o],tt[o],dn[o]-1,E[o])
            else:
                o=np.argsort(ky); W1[ia]=(ky[o],mv[o],dn[o]-1); K=[];EE=[];GG=[]
                for g in range(4):
                    m=dn==2*g+1; v=dn==2*g+2
                    if m.sum()<10 or v.sum()<10: continue
                    o=np.argsort(ky[m]); ku,mu=ky[m][o],mv[m][o]; o=np.argsort(ky[v]); kv,m2=ky[v][o],mv[v][o]; j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=np.abs(kv[j]-ku)<30
                    K.append(.5*(ku+kv[j])[ok]); EE.append(sc.wall_MeV((mu+m2[j])[ok],a+str(g+1))[0]); GG.append(np.full(ok.sum(),g))
                K,EE,GG=map(np.concatenate,(K,EE,GG)); o=np.argsort(K); WG[ia]=(K[o],EE[o],GG[o])
            print(r,iu,fam+a,len(dn),f'{time.time()-t00:.0f}s',flush=True)
    def mx(k,src,sh,w=40.,sel=None):
        """largest value of src within +-w of k+sh, and its index"""
        K,V=src[0],src[1]; i=np.searchsorted(K,k+sh-w); j=np.searchsorted(K,k+sh+w); n=j-i; o=np.zeros(len(k)); ii=np.full(len(k),-1)
        q=np.repeat(np.arange(len(k)),n); z=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+np.repeat(i,n); s=np.lexsort((V[z],q)); q,z=q[s],z[s]; last=np.r_[q[1:]!=q[:-1],True] if len(q) else np.zeros(0,bool); o[q[last]]=V[z[last]]; ii[q[last]]=z[last]; return o,ii
    for a in range(4):
        ky,tt,bb,E=P[a]; m=E>2; k=ky[m]; D=dict(t=tt[m],b=(ky[m]//1e9).astype('i4'),bar=(2*a+bb[m]).astype('i1'),E=E[m])
        for sh,tg in((0.,''),(600.,'x')):
            g,ii=mx(k,WG[a],sh); D['gE'+tg]=g; D['gi'+tg]=np.where(ii>=0,WG[a][2][np.maximum(ii,0)],-1).astype('i1'); D['g1'+tg]=mx(k,W1[a],sh)[0]
            z=np.zeros(len(k))
            for q in(0,1): s=P[a][2]==q; v=mx(k,(ky[s],E[s]),sh)[0]; z=np.where(bb[m]==q,z,v)
            D['oE'+tg]=z
            for c in range(4):
                if c==a: continue
                n='op' if c==OPP[a] else 'n%d'%sum(1 for h in range(c) if h not in(a,OPP[a])); D['p'+n+tg]=mx(k,(P[c][0],P[c][3]),sh)[0]; D['w'+n+tg]=mx(k,WG[c],sh)[0]
        D=pd.DataFrame(D); D['f']=iu; RES.append(D)
D=pd.concat(RES); D=D.astype({c:'f4' for c in D.columns if D[c].dtype==float}); D.to_parquet(f'run/q_{r}.parquet',index=False); json.dump(dict(run=r,period=per,nb=len(JB),Q=float(JQ),ded=ND,T0=T0),open(f'run/q_{r}.json','w')); print(r,per,'bunches',len(JB),'Q',JQ,'dedicated',ND,'rows',len(D),f'{time.time()-t00:.0f}s')
