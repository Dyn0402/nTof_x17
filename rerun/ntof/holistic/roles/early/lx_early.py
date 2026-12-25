"""lx_early.py RUN NBUNCH OUTDIR -- (lxplus) singles histograms (family, det, pulse class, log t, log amp) from 0.05 ms and wall-group x plastic pairs from 0.2 ms with both wall ends. Based on yields/lx_reduce.py"""
import sys
_a=sys.argv; exec(open('/tmp/x17yields_reduce.py').read().split("mV=.0306")[0]); sys.argv=_a
mV=.0306; r=int(_a[1]); NB=int(_a[2]); out=_a[3]; fn=f'{out}/e_{r}.npz'; T0=time.time()
if os.path.exists(fn): sys.exit()
files=url(r); TE=np.geomspace(.05,102.4,67)  # 6 per octave
AE=np.geomspace(1.5,3000,67); IDX=None; P=[]; H={}; done={}; bl=set()
for fl in files:
    xf=XF('root://eospublic.cern.ch/'+fl); f=uproot.open(xf); ib=f['index']; IX={q:ib[q].array(library='np') for q in('BunchNumber','PulseIntensity')}; qd=dict(zip(IX['BunchNumber'],IX['PulseIntensity'])); D={}
    for i,a in enumerate('ABCD'):
        for fam in('WAL','PSS','LIQ'):
            if fam+a not in f or not f[fam+a].num_entries: continue
            t=f[fam+a]; n=t.num_entries; e1=int(n*min(1.,1.2*NB/max(len(qd),1))) if len(files)==1 else n; res=[]
            for s in range(0,e1,6000000):
                e=min(s+6000000,e1); R=[]
                for b in('BunchNumber','detn','tof','tflash','amp'):
                    B=t[b]; off=np.asarray(B.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(B.member('fBasketSeek')[j]),int(B.member('fBasketBytes')[j])) for j in range(j0,min(j1,B.member('fWriteBasket')))]
                xf.pre(R); d=t.arrays(['BunchNumber','detn','tof','tflash','amp'],library='np',entry_start=s,entry_stop=e); tf=d['tflash']; m=np.median(tf[tf>0]) if (tf>0).any() else 11600.; tt=d['tof']-np.where(np.abs(tf-m)<200,tf,m); q=tt>5e4; res.append((d['BunchNumber'][q],d['detn'][q].astype('i1'),tt[q],d['amp'][q]*mV,d['tof'][q]))
            D[fam+a]=[np.concatenate(x) for x in zip(*res)]
    if not D: continue
    lim=min(x[0].max() for k,x in D.items() if k[:3]!='LIQ'); ub=np.array([b for b in np.unique(np.concatenate([D[k][0] for k in D if k[:3]=='WAL'])) if b<lim or len(files)>1][:NB]); bl|=set((int(b),float(qd.get(b,0))) for b in ub)
    for k in D:
        x=D[k]; q=np.isin(x[0],ub); D[k]=x=[y[q] for y in x]; hi=np.isin(x[0],[b for b in ub if qd.get(b,0)>5.5e12]).astype(int)
        for dn in np.unique(x[1]):
            u=x[1]==dn; h=np.histogramdd((hi[u],x[2][u]/1e6,x[3][u]),bins=(np.arange(3)-.5,TE,AE))[0]; H[f'{k}{dn}']=H.get(f'{k}{dn}',0)+h.astype('f4')
    for i,a in enumerate('ABCD'):
        if 'WAL'+a not in D or 'PSS'+a not in D: continue
        W=[y[(D['WAL'+a][2]>2e5)&(D['WAL'+a][3]>=4)] for y in D['WAL'+a]]; S=[y[(D['PSS'+a][2]>1.9e5)&(D['PSS'+a][3]>=35)] for y in D['PSS'+a]]; key=lambda b,t:b.astype('f8')*1e9+t
        for g in range(4):
            u=W[1]==2*g+1; v=W[1]==2*g+2; ku=key(W[0][u],W[4][u]); o=np.argsort(ku); ku=ku[o]; au=W[3][u][o]; tu=W[2][u][o]; bu=W[0][u][o]; kv=key(W[0][v],W[4][v]); o=np.argsort(kv); kv=kv[o]; av=W[3][v][o]
            if len(ku)==0 or len(kv)<2: continue
            j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=(np.abs(kv[j]-ku)<60)&(au+av[j]>=20); ku,tu,bu,w1,w2=ku[ok],tu[ok],bu[ok],au[ok],av[j][ok]
            for b in(1,2):
                s=S[1]==b; ks=key(S[0][s],S[4][s]); o=np.argsort(ks); ks=ks[o]; as_=S[3][s][o]; l=np.searchsorted(ks,ku-250); h=np.searchsorted(ks,ku+250); n=h-l; ii=np.repeat(np.arange(len(ku)),n); jj=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+l[ii]
                P.append(np.rec.fromarrays([bu[ii].astype('i4'),(tu[ii]/1e6).astype('f4'),(ks[jj]-ku[ii]).astype('f4'),np.full(len(ii),i,'i1'),np.full(len(ii),g,'i1'),np.full(len(ii),b,'i1'),w1[ii].astype('f4'),w2[ii].astype('f4'),as_[jj].astype('f4')],names='bunch,t,dt,arm,grp,bar,w1,w2,p'))
    if len(bl)>=NB: break
P=np.concatenate(P); np.savez_compressed(fn[:-4]+'.tmp.npz',P=P,bunches=np.array(sorted(bl)),TE=TE,AE=AE,**{'H_'+k:v for k,v in H.items()}); os.rename(fn[:-4]+'.tmp.npz',fn)
print(r,files[0],len(files),'bunches',len(bl),'pairs',len(P),f'{time.time()-T0:.0f}s',flush=True)
