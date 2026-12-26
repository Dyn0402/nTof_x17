"""ev.py -- red/lt_<run>.npz -> ev/<run>.npz: triggers (b,t,arm,bar,E,W,ctl), bunch charges, and windows without protons treated with the same emulation. E = plastic MeV with calo's 12B response per bar."""
import numpy as np,glob,os,sys,pandas as pd
D='/media/ucla/work/ntof_pass2/holistic2/lifetime/'; H='/media/ucla/work/ntof_pass2/holistic/'
K=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]]); _r=pd.read_csv(H+'calo/b12_response.csv'); F=_r.f.to_numpy().reshape(4,2); C=_r.c.to_numpy().reshape(4,2)
_e=pd.read_csv(H+'scint/edges_final.csv'); WE=_e[_e.kind=='wall'].T_mV.to_numpy().reshape(4,4); PE=_e[_e.kind=='plastic'].T_mV.to_numpy().reshape(4,2); WM=_e[_e.kind=='wall'].edge_MeV.to_numpy().reshape(4,4)
def E_of(a,b,mv): P=mv/K[a,b]; return P/np.maximum(F[a,b]-C[a,b]*P,.05)
def mV_of(a,b,E): return K[a,b]*F[a,b]*E/(1+C[a,b]*E)
DT=np.array([33.,33.,33.,33.]); HW=38.
def merge(b,t,a,g,bar,w,p):
    """one trigger per arm within 200 ns: the largest plastic pulse; edges on group and bar"""
    k=(w>=WE[a,g])&(p>=PE[a,bar]); b,t,a,g,bar,w,p=[x[k] for x in(b,t,a,g,bar,w,p)]; o=np.lexsort((t,b,a)); b,t,a,g,bar,w,p=[x[o] for x in(b,t,a,g,bar,w,p)]
    if not len(b): return b,t,a,bar,p,w,g
    nw=np.r_[True,(np.diff(b)!=0)|(np.diff(a)!=0)|(np.diff(t)>2e-4)]; gi=np.cumsum(nw)-1; o=np.lexsort((-p,gi)); f=o[np.r_[True,np.diff(gi[o])!=0]]; return b[f],t[nw],a[f],bar[f],p[f],w[f],g[f]
def pairs(Z):
    """ZP pulses -> wall-plastic pairs as in lt_reduce (dt = plastic - wall)"""
    O=[]; key=Z['b']*1e9+Z['t']
    for i in range(4):
        for bar in(0,1):
            s=(Z['det']==4+i)&(Z['ch']==bar+1)&(Z['a']>=80); ks=key[s]; o=np.argsort(ks); ks=ks[o]; ap=Z['a'][s][o]
            for g in range(4):
                E=[]
                for v in(1,2): u=(Z['det']==i)&(Z['ch']==2*g+v)&(Z['a']>=4); o=np.argsort(key[u]); E.append((key[u][o],Z['a'][u][o],Z['t'][u][o],Z['b'][u][o]))
                (ku,au,tu,bu),(kv,av,_,_)=E
                if len(ku)==0 or len(kv)<2 or len(ks)==0: continue
                j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); w=au+av[j]; ok=(np.abs(kv[j]-ku)<60)&(w>=20); ku,tu,bu,w=ku[ok],tu[ok],bu[ok],w[ok]
                l=np.searchsorted(ks,ku-100); h=np.searchsorted(ks,ku+100); n=h-l; ii=np.repeat(np.arange(len(ku)),n); jj=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+l[ii]
                O.append(np.stack([bu[ii],tu[ii]/1e6,ks[jj]-ku[ii],np.full(len(ii),i),np.full(len(ii),g),np.full(len(ii),bar),w[ii],ap[jj]],1))
    return np.concatenate(O) if O else np.zeros((0,8))
def pk(dt):
    h,e=np.histogram(dt,np.arange(-100,101,10)); c=e[h.argmax()]+5; return np.median(dt[abs(dt-c)<30])
def do(f):
    r=int(f[-10:-4]); o=f'{D}ev/{r}.npz'
    if os.path.exists(o): return
    z=np.load(f); T=z['T']; out={}
    if len(T):
        a=(T['id']>>4).astype(int); g=(T['id']>>2&3).astype(int); bar=(T['id']>>1&1).astype(int); ctl=(T['id']&1).astype(int); dtc=np.array([pk(T['dt'][(a==i)&(ctl==0)&(T['t']>8)&(T['p']>150)]) for i in range(4)]); ok=np.abs(T['dt']-dtc[a])<HW; R=[]
        for c in(0,1):
            k=ok&(ctl==c); b,t,a_,ba,p,w,g_=merge(T['b'][k],T['t'][k],a[k],g[k],bar[k],T['w'][k],T['p'][k]); R.append(np.rec.fromarrays([b.astype('i4'),t.astype('f4'),a_.astype('i1'),ba.astype('i1'),E_of(a_,ba,p).astype('f4'),(w/WE[a_,g_]*WM[a_,g_]).astype('f4'),g_.astype('i1'),np.full(len(b),c,'i1')],names='b,t,a,bar,E,W,g,ctl'))
        out['T']=np.concatenate(R); out['dtc']=dtc
    if len(z['ZP']):
        P=pairs(z['ZP']); a,g,bar=P[:,3].astype(int),P[:,4].astype(int),P[:,5].astype(int); k=np.zeros(len(P),bool)
        for i in range(4):
            q=a==i; c=out['dtc'][i] if 'dtc' in out else (pk(P[q&(P[:,7]>150),2]) if (q&(P[:,7]>150)).sum()>30 else 33.); k|=q&(np.abs(P[:,2]-c)<HW)
        b,t,a_,ba,p,w,g_=merge(P[k,0],P[k,1],a[k],g[k],bar[k],P[k,6],P[k,7]); out['Z']=np.rec.fromarrays([b.astype('i4'),t.astype('f4'),a_.astype('i1'),ba.astype('i1'),E_of(a_,ba,p).astype('f4'),(w/WE[a_,g_]*WM[a_,g_]).astype('f4')],names='b,t,a,bar,E,W')
    np.savez_compressed(o,bn=z['bn'],q=z['q'],ZB=z['ZB'],pkb=z['pk_BunchNumber'],pkt=z['pk_psTime'],pkq=z['pk_PulseIntensity'],LC=z['LC'],SP=z['SP'],SW=z['SW'],GAP=z['GAP'],**out)
if __name__=='__main__':
    os.makedirs(D+'ev',exist_ok=True)
    for f in sorted(glob.glob(D+'red/lt_*.npz')):
        try: do(f); 
        except Exception as e: print(f,repr(e)[:200])
    print(len(glob.glob(D+'ev/*.npz')))
