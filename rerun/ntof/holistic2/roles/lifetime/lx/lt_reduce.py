"""lt_reduce.py RUN OUTDIR [MAXBUNCH] -- (lxplus) reduction of one n_TOF run for the lifetime measurement. t = tof - tflash.
beam bunches, t > 3 ms: T = wall group (top+bottom) x plastic pulse pairs, w >= 20 mV, p >= 80 mV, |dt| < 100 ns (ctl 0) or the plastic pulse 3 us later (ctl 1, accidentals)
 M = delayed pulse pairs in the same plastic bar, 0.15-25 us apart, first >= 60, second >= 80 mV, t > 25 ms ; SP = spectra of plastic singles [arm,bar,time slice,mV] ; SW same for wall groups
 GAP = log10 gap of consecutive pulses of a channel [tree P/W, slice, bin] ; LC = per bunch, counts in 60-79 ms: plastic >= 50 per arm, wall groups >= 15 per arm
windows without protons: ZP all pulses (tree id 0-3 WAL, 4-7 PSS, 8-11 LIQ; detn; tof; mV)."""
import sys,os,time,numpy as np,uproot
s_=open('/tmp/x17yields_reduce.py').read(); exec(s_[:s_.index('mV=.0306')])
mV=.0306; r=int(sys.argv[1]); out=sys.argv[2]; NB=int(sys.argv[3]) if len(sys.argv)>3 else 10**9; fn=f'{out}/lt_{r}.npz'
if os.path.exists(fn): sys.exit()
T0=time.time(); xf=XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root'); f=uproot.open(xf)
ix={q:f['index'][q].array(library='np') for q in f['index'].keys()}; pk={q:f['PKUP'][q].array(library='np') for q in('BunchNumber','PulseIntensity','psTime','time','date')}
bn=np.sort(ix['BunchNumber'])[:NB]; Q=dict(zip(ix['BunchNumber'],ix['PulseIntensity'])); q=np.array([Q[b] for b in bn]); ZB=bn[q<1e11]; TS=np.array([3,5,8,12,20,30,45,60,79.5])*1e6; AE=np.r_[np.arange(0,1000,20),np.arange(1000,3001,100)]; GE=np.linspace(1.5,6.5,101)
def rng(t,names,s,e):
    R=[]
    for b in names:
        B=t[b]; off=np.asarray(B.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(B.member('fBasketSeek')[j]),int(B.member('fBasketBytes')[j])) for j in range(j0,min(j1,B.member('fWriteBasket')))]
    pre2(R)
from concurrent.futures import ThreadPoolExecutor as TP
FS=[xf.f]+[XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root').f for _ in range(3)]; TIO=[0.]
def pre2(R):
    t_=time.time(); xf.c={}; R=sorted(set(R)); L=[]; 
    for o,n in R:                                      # join neighbours less than 40 kB apart
        if L and o-(L[-1][0]+L[-1][1])<40000 and o+n-L[-1][0]<1900000: L[-1][1]=o+n-L[-1][0]; L[-1][2].append((o,n))
        else: L.append([o,n,[(o,n)]])
    for x in [x for x in L if x[1]>1900000]:
        st,d=xf.f.read(x[0],x[1])
        if not st.ok: raise IOError(st.message)
        for o,n in x[2]: xf.c[o]=bytes(d[o-x[0]:o-x[0]+n])
    L=[x for x in L if x[1]<=1900000]
    C=[L[i:i+250] for i in range(0,len(L),250)]
    def go(a):
        k,c=a; st,v=FS[k%4].vector_read([(x[0],x[1]) for x in c])
        if not st.ok: raise IOError(st.message)
        for x,ch in zip(c,v.chunks):
            m=memoryview(ch.buffer)
            for o,n in x[2]: xf.c[o]=bytes(m[o-x[0]:o-x[0]+n])
    with TP(4) as p: list(p.map(go,enumerate(C)))
    TIO[0]+=time.time()-t_
CI={}; TR=[d+a for d in('WAL','PSS','LIQ') for a in 'ABCD']
def pick(tr,js,br='BunchNumber'):
    B=f[tr][br]; pre2([(int(B.member('fBasketSeek')[j]),int(B.member('fBasketBytes')[j])) for j in js])
for tr in TR:                                              # coarse index: first bunch of every 8th basket
    if tr not in f or not f[tr].num_entries: continue
    B=f[tr]['BunchNumber']; off=np.asarray(B.entry_offsets); js=np.arange(0,B.num_baskets,16); nb=B.member('fWriteBasket'); pick(tr,[j for j in js if j<nb])
    CI[tr]=(off[js],np.maximum.accumulate(np.array([B.array(library='np',entry_start=int(off[j]),entry_stop=int(off[j])+1)[0] for j in js])))
print(r,'index',f'{time.time()-T0:.0f}s io {TIO[0]:.0f}s',flush=True)
def span(tr,b0,b1):
    o,b=CI[tr]; i=max(np.searchsorted(b,b0,'left')-1,0); j=np.searchsorted(b,b1,'right'); return int(o[i]),int(o[j]) if j<len(o) else f[tr].num_entries
def rd(tr,b0,b1,lo):
    """pulses of bunches b0..b1; pulses of windows without protons go to Z (all amplitudes)"""
    t=f[tr]; O=[]; i,j=span(tr,b0,b1); N=['BunchNumber','detn','tof','amp','tflash']; it=TR.index(tr)
    for s in range(i,j,3000000):
        e=min(s+3000000,j); rng(t,N,s,e); d=t.arrays(N,library='np',entry_start=s,entry_stop=e); b=d['BunchNumber']; w=(b>=b0)&(b<=b1); z=w&np.isin(b,ZB)
        if z.any(): Z.append(np.rec.fromarrays([b[z].astype('i4'),np.full(z.sum(),it,'i1'),d['detn'][z].astype('i1'),d['tof'][z].astype('f8'),(d['amp'][z]*mV).astype('f4')],names='b,det,ch,t,a'))
        tt=d['tof']-d['tflash']; k=w&~z&(d['tflash']>0)&(tt>3e6)&(d['amp']*mV>=lo); O.append((b[k],d['detn'][k],tt[k],d['amp'][k]*mV,d['tof'][k]))
    return [np.concatenate(x) for x in zip(*O)] if O else [np.zeros(0)]*5
Z=[]; T=[]; M=[]; SP=np.zeros((4,2,8,len(AE)-1)); SW=np.zeros((4,4,8,len(AE)-1)); GAP=np.zeros((2,8,100)); LC=np.zeros((len(bn),8),'i4'); STEP=400; beam=len(ZB)<len(bn)
key=lambda b,t:b.astype('f8')*1e9+t
if beam and len(ZB):                                        # liquids: only the windows without protons (exact entries first)
    for tr in TR[8:]:
        if tr not in CI: continue
        B=f[tr]['BunchNumber']; off=np.asarray(B.entry_offsets); nb=B.member('fWriteBasket'); J=set()
        for z in ZB: i,j=span(tr,z,z); J|=set(range(np.searchsorted(off,i,'right')-1,min(np.searchsorted(off,j,'left'),nb)))
        J=sorted(J); pick(tr,J); E=[]
        for j in J:
            v=B.array(library='np',entry_start=int(off[j]),entry_stop=int(off[j+1])); k=np.flatnonzero(np.isin(v,ZB))
            if len(k): E.append((j,off[j]+k[0],off[j]+k[-1]+1))
        for c_ in range(0,len(E),100):
            R=[]
            for j,x,y in E[c_:c_+100]:
                for n in('BunchNumber','detn','tof','amp'):
                    C=f[tr][n]; o2=np.asarray(C.entry_offsets); R+=[(int(C.member('fBasketSeek')[q_]),int(C.member('fBasketBytes')[q_])) for q_ in range(np.searchsorted(o2,x,'right')-1,min(np.searchsorted(o2,y,'left'),C.member('fWriteBasket')))]
            pre2(R)
            for j,x,y in E[c_:c_+100]:
                d=f[tr].arrays(['BunchNumber','detn','tof','amp'],library='np',entry_start=int(x),entry_stop=int(y)); k=np.isin(d['BunchNumber'],ZB); Z.append(np.rec.fromarrays([d['BunchNumber'][k].astype('i4'),np.full(k.sum(),TR.index(tr),'i1'),d['detn'][k].astype('i1'),d['tof'][k].astype('f8'),(d['amp'][k]*mV).astype('f4')],names='b,det,ch,t,a'))
    print(r,'liq',f'{time.time()-T0:.0f}s io {TIO[0]:.0f}s',flush=True)
if not beam:
    for tr in TR:
        if tr in CI: rd(tr,bn[0],bn[-1],0)
if beam:
  for c in range(0,len(bn),STEP):
    b0=bn[c]; b1=bn[min(c+STEP,len(bn))-1]
    for i,a in enumerate('ABCD'):
        if 'WAL'+a not in CI or 'PSS'+a not in CI: continue
        W=rd('WAL'+a,b0,b1,4.); S=rd('PSS'+a,b0,b1,50.)
        ps=[]
        for b in(0,1):
            s=S[1]==b+1; ks=key(S[0][s],S[4][s]); o=np.argsort(ks); ks=ks[o]; as_=S[3][s][o]; ts=S[2][s][o]; bs=S[0][s][o]; ps.append((ks,as_,ts,bs)); SP[i,b]+=np.histogram2d(ts,as_,[TS,AE])[0]; g=np.diff(ks); l=np.digitize(ts[1:],TS)-1
            ok=(g<1e7)&(g>0)&(l>=0)&(l<8); np.add.at(GAP[0],(l[ok],np.clip(((np.log10(g[ok])-1.5)*20).astype(int),0,99)),1); z=ts>60e6; LC[:,i]+=np.bincount(np.searchsorted(bn,bs[z&(ts<79e6)]),minlength=len(bn))
            for n in(1,2,3):
                g=ks[n:]-ks[:-n]; ok=(g>150)&(g<25000)&(as_[:-n]>=60)&(as_[n:]>=80)&(ts[:-n]>25e6); M.append(np.rec.fromarrays([bs[:-n][ok].astype('i4'),(ts[:-n][ok]/1e6).astype('f4'),g[ok].astype('f4'),as_[:-n][ok].astype('f4'),as_[n:][ok].astype('f4'),np.full(ok.sum(),i*2+b,'i1')],names='b,t,g,a1,a2,bar'))
        for g in range(4):
            E=[]
            for v in(1,2):
                u=W[1]==2*g+v; ku=key(W[0][u],W[4][u]); o=np.argsort(ku); E.append((ku[o],W[3][u][o],W[2][u][o],W[0][u][o]))
            (ku,au,tu,bu),(kv,av,_,_)=E; d=np.diff(ku); l=np.digitize(tu[1:],TS)-1; ok=(d<1e7)&(d>0)&(l>=0)&(l<8); np.add.at(GAP[1],(l[ok],np.clip(((np.log10(d[ok])-1.5)*20).astype(int),0,99)),1)
            if len(ku)==0 or len(kv)<2: continue
            j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=(np.abs(kv[j]-ku)<60)&(au+av[j]>=15); ku,tu,bu,ws=ku[ok],tu[ok],bu[ok],(au+av[j])[ok]
            SW[i,g]+=np.histogram2d(tu,ws,[TS,AE])[0]; z=(tu>60e6)&(tu<79e6); LC[:,4+i]+=np.bincount(np.searchsorted(bn,bu[z]),minlength=len(bn)); k=ws>=20; ku,tu,bu,ws=ku[k],tu[k],bu[k],ws[k]
            for b in(0,1):
                ks,as_,_,_=ps[b]; h=as_>=80; ks=ks[h]; as_=as_[h]
                for ctl,sh in((0,0.),(1,3000.)):
                    l=np.searchsorted(ks,ku+sh-100); h=np.searchsorted(ks,ku+sh+100); n=h-l; ii=np.repeat(np.arange(len(ku)),n); jj=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+l[ii]
                    T.append(np.rec.fromarrays([bu[ii].astype('i4'),(tu[ii]/1e6).astype('f4'),(ks[jj]-ku[ii]-sh).astype('f4'),np.full(len(ii),i*16+g*4+b*2+ctl,'i1'),ws[ii].astype('f4'),as_[jj].astype('f4')],names='b,t,dt,id,w,p'))
    if c%800==0: print(r,c,f'{time.time()-T0:.0f}s io {TIO[0]:.0f}s',flush=True)
cat=lambda x:np.concatenate(x) if x else np.zeros(0)
np.savez_compressed(fn[:-4]+'.tmp.npz',T=cat(T),M=cat(M),ZP=cat(Z),SP=SP,SW=SW,GAP=GAP,LC=LC,bn=bn,q=q,ZB=ZB,TS=TS,AE=AE,GE=GE,**{'ix_'+k:v for k,v in ix.items()},**{'pk_'+k:v for k,v in pk.items()}); os.rename(fn[:-4]+'.tmp.npz',fn)
print('DONE',r,'bunches',len(bn),'zero',len(ZB),'T',sum(map(len,T)),'M',sum(map(len,M)),'Z',sum(map(len,Z)),f'{time.time()-T0:.0f}s',flush=True)
