"""lx_reduce.py RUN NBUNCH OUTDIR [skipbunch] -- (runs on lxplus) all wall-group x plastic pulse pairs after 0.8 ms from the full n_TOF trees.
out: pairs_<run>.npz: bunch,t_us(wall),dt_ns(plastic-wall),arm,grp,bar,w_mV(top+bottom),p_mV ; index arrays (bunch,PI,psTime,time,date,pspulse); hw/hp = singles counts per arm vs time."""
import sys,os,time,io,numpy as np,uproot
from XRootD import client
class XF(io.RawIOBase):
    def __init__(s,url):
        s.f=client.File(); st,_=s.f.open(url)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.c={}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def pre(s,rs):
        s.c={}; big=[x for x in rs if x[1]>1900000]; rs=[x for x in rs if x[1]<=1900000]
        for o,n in big:
            st,d=s.f.read(o,n)
            if not st.ok: raise IOError(st.message)
            s.c[o]=d
        for i in range(0,len(rs),500):
            st,v=s.f.vector_read(rs[i:i+500])
            if not st.ok: raise IOError(st.message)
            for c in v.chunks: s.c[c.offset]=c.buffer
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        d=s.c.get(s.p)
        if d is not None and len(d)>=n: d=d[:n]
        else:
            st,d=s.f.read(s.p,n)
            if not st.ok: raise IOError(st.message)
        s.p+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def url(r):
    fs=client.FileSystem('root://eospublic.cern.ch')
    for p in (f'/eos/experiment/ntof/processing/official/done/run{r}.root',f'/eos/experiment/ntof/data/x17/reproc/prod_v12/{r}',f'/eos/experiment/ntof/data/x17/reproc/prod_v12/{r}/completed/{r}',f'/eos/experiment/ntof/processing/official/completed/{r}',f'/eos/experiment/ntof/processing/official/completed/{r}/completed/{r}',f'/eos/experiment/ntof/data/x17/reproc/prod_v11/{r}'):
        st,i=fs.stat(p)
        if not st.ok: continue
        if p.endswith('.root'):
            if i.size>1e4 and 'PKUP' in uproot.open(XF('root://eospublic.cern.ch/'+p)): return [p]
            continue
        st,l=fs.dirlist(p)
        f=sorted(p+'/'+e.name for e in l if e.name.endswith('.root') and e.name.startswith('run'))
        if f: return f
    raise IOError('no file for '+str(r))
mV=.0306; r=int(sys.argv[1]); NB=int(sys.argv[2]); out=sys.argv[3]; SK=int(sys.argv[4]) if len(sys.argv)>4 else 0
fn=f'{out}/zero_{r}.npz'
if os.path.exists(fn): sys.exit()
T0=time.time(); files=url(r); TB=np.r_[np.arange(.8,10,.2),np.arange(10,80.1,1)]*1e6
P=[];HW=np.zeros((4,len(TB)-1));HP=np.zeros((4,2,len(TB)-1)); WBN=np.zeros((4,2,20000),'i4'); PBN=np.zeros((4,2,20000),'i4'); IDX=None; got=0; bl=set()
for fl in files:
    xf=XF('root://eospublic.cern.ch/'+fl); f=uproot.open(xf)
    k=f['PKUP']; I1={q:k[q].array(library='np') for q in('BunchNumber','PulseIntensity','psTime','time','date','PSpulse')}
    if IDX is not None: IDX={q:np.concatenate([IDX[q],I1[q]]) for q in I1}
    if IDX is None: IDX={q:k[q].array(library='np') for q in('BunchNumber','PulseIntensity','psTime','time','date','PSpulse')}; ib=f['index']; IX={q:ib[q].array(library='np') for q in ib.keys()}
    nbf=None; ZB=IX['BunchNumber'][IX['PulseIntensity']<1e11]
    for i,a in enumerate('ABCD'):
        def rd(tree,lo):
            if tree not in f: return None
            t=f[tree]; n=t.num_entries
            if not n: return None
            BN=t['BunchNumber']; off=np.asarray(BN.entry_offsets); nbk=BN.member('fWriteBasket'); sk,by=BN.member('fBasketSeek'),BN.member('fBasketBytes'); st=12
            samp=np.arange(0,nbk,st); xf.pre([(int(sk[j]),int(by[j])) for j in samp]); fb=np.array([BN.array(library='np',entry_start=int(off[j]),entry_stop=int(off[j])+1)[0] for j in samp]); fb=np.maximum.accumulate(fb)
            need=set()
            for z in ZB:
                lo_=max(np.searchsorted(fb,z,'left')-1,0); hi_=min(np.searchsorted(fb,z,'right'),len(samp)-1); need|=set(range(int(samp[lo_]),int(min(samp[hi_]+st if hi_==len(samp)-1 else samp[hi_]+1,nbk))))
            need=sorted(need); res=[]; rg=[]
            if not need: return [np.zeros(0)]*5
            xf.pre([(int(sk[j]),int(by[j])) for j in need]); ed=[]
            for j in need:
                v=BN.array(library='np',entry_start=int(off[j]),entry_stop=int(off[j+1])); zz=np.isin(v,ZB)
                if zz.any(): i=np.flatnonzero(zz); ed.append((int(off[j]+i[0]),int(off[j]+i[-1]+1)))
            for x,y in ed:
                if rg and x-rg[-1][1]<20000: rg[-1][1]=y
                else: rg.append([x,y])
            if not rg: return [np.zeros(0)]*5
            for s,e in rg:
                R=[]
                for b in('BunchNumber','detn','tof','amp'):
                    B=t[b]; off=np.asarray(B.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(B.member('fBasketSeek')[j]),int(B.member('fBasketBytes')[j])) for j in range(j0,min(j1,B.member('fWriteBasket')))]
                xf.pre(R); d=t.arrays(['BunchNumber','detn','tof','amp'],library='np',entry_start=s,entry_stop=e); bb=d['BunchNumber']; q=np.isin(bb,ZB)&(d['amp']*mV>=lo); res.append((bb[q],d['detn'][q],d['tof'][q],d['amp'][q]*mV,d['tof'][q]))
            return [np.concatenate(x) for x in zip(*res)]
        W=rd('WAL'+a,4.); S=rd('PSS'+a,50.)
        if W is None or S is None: continue
        ub=np.asarray(ZB)
        pass
        if nbf is None: nbf=ub
        W=[x[np.isin(W[0],nbf)] for x in W]; S=[x[np.isin(S[0],nbf)] for x in S]
        for b in(0,1): HP[i,b]+=np.histogram(S[2][(S[1]==b+1)&(S[3]>=100)],TB)[0]; PBN[i,b]+=np.bincount(S[0][S[1]==b+1].astype(int),minlength=20000)[:20000].astype('i4')
        key=lambda b,t:b.astype('f8')*1e9+t
        for g in range(4):
            u=W[1]==2*g+1; v=W[1]==2*g+2; ku=key(W[0][u],W[4][u]); o=np.argsort(ku); ku=ku[o]; au=W[3][u][o]; tu=W[2][u][o]; bu=W[0][u][o]
            kv=key(W[0][v],W[4][v]); o=np.argsort(kv); kv=kv[o]; av=W[3][v][o]
            if len(ku)==0 or len(kv)==0: continue
            j=np.clip(np.searchsorted(kv,ku),1,max(len(kv)-1,1)); j=np.minimum(j,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=(np.abs(kv[j]-ku)<60)&(au+av[j]>=15)
            ku,tu,bu,ws=ku[ok],tu[ok],bu[ok],(au+av[j])[ok]; HW[i]+=np.histogram(tu[ws>=25],TB)[0]
            for q_,c_ in((0,15.),(1,40.)): WBN[i,q_]+=np.bincount(bu[ws>=c_].astype(int),minlength=20000)[:20000].astype('i4')
            for b in(1,2):
                s=S[1]==b; ks=key(S[0][s],S[4][s]); o=np.argsort(ks); ks=ks[o]; as_=S[3][s][o]
                l=np.searchsorted(ks,ku-400); h=np.searchsorted(ks,ku+400); n=h-l; ii=np.repeat(np.arange(len(ku)),n); jj=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+l[ii]
                P.append(np.rec.fromarrays([bu[ii].astype('i4'),(tu[ii]/1e3).astype('f4'),(ks[jj]-ku[ii]).astype('f4'),np.full(len(ii),i,'i1'),np.full(len(ii),g,'i1'),np.full(len(ii),b,'i1'),ws[ii].astype('f4'),as_[jj].astype('f4')],names='bunch,t_us,dt,arm,grp,bar,w,p'))
    if nbf is not None: bl|=set(nbf.tolist())
    if len(bl)>=NB: break
P=np.concatenate(P); np.savez_compressed(fn[:-4]+'.tmp.npz',P=P,bunches=np.array(sorted(bl)),HW=HW,HP=HP,WBN=WBN[:,:,np.array(sorted(bl)).astype(int)],PBN=PBN[:,:,np.array(sorted(bl)).astype(int)],TB=TB,**{'pk_'+k:v for k,v in IDX.items()},**{'ix_'+k:v for k,v in IX.items()}); os.rename(fn[:-4]+'.tmp.npz',fn)
print(r,files[0],len(files),'bunches',len(bl),'pairs',len(P),f'{time.time()-T0:.0f}s',flush=True)
