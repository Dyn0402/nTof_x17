"""raw11.py RUN [MAXBUNCH] -- raw flash_tail traces of the plastics, 5 us - 10 ms, own finder with two amplitudes (height above the local baseline, and joint fit with the neighbours).
S: single bunches ; M: sum of two bunches of one class ; M3: sum of three ; J: single bunch with template pulses of a late-time spectrum added every 3 us (response of the chain to a hard pulse) -> r_<run>.npz"""
import sys; A_=sys.argv; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); import awkward as ak; from scipy.signal import find_peaks; from scipy.ndimage import uniform_filter1d
from ntof_calorimetry import scint_cal as sc; from ntof_scint_recovery.inject import tmpl,fit_multi,comb; from ntof_scint_recovery.flash_summary import C_FALLBACK,DET_NAMES
r=int(A_[1]); MB=int(A_[2]) if len(A_)>2 else 999; T0=time.time(); G=.0306; rg=np.random.default_rng(r); D='/eos/experiment/ntof/data/x17/flash_tail/%d/'%r; fs=client.FileSystem('root://eospublic.cern.ch'); fl=sorted(D+e.name for e in fs.dirlist(D)[1] if e.name.endswith('.root'))
TB=1e4*10**(np.arange(-3,27)/8.); MV=np.geomspace(4,1900,161); NT=len(TB)-1; NL=10_000_000; T1=4200; BAR=[a+k for a in 'ABCD' for k in '12']
tg='3He' if r>=224455 else 'B4C' if r>=224450 else 'none'; GA=np.load('gains.npz')['g_'+tg]; GA=np.concatenate([np.repeat(GA[:,:,:1],3,2),GA[:,:,:26]],2); TAB=[]; RH=[float(sc.plastic_mV(1.,b,run=r)) for b in BAR]
def hc(c,i,pk,h,f):
    """hard counts per bin: [height, fit] x [nominal scale, scale with the measured gain]"""
    o=np.zeros((2,2,NT)); t=np.digitize(pk,TB)-1; ok=(t>=0)&(t<NT); g=GA[c,i,np.clip(t,0,NT-1)]
    for a,x in enumerate((h,f)):
        E=sc.plastic_MeV(x.astype(float),BAR[i],run=r)[0]
        for u,e in enumerate((E,E/g)): o[a,u]=np.bincount(t[ok&(e>3)&(e<7)],minlength=NT)
    return o
K=('S','M','M3','J','J0'); H={k:np.zeros((2,2,8,NT,len(MV)-1)) for k in K}; N={k:np.zeros((2,8)) for k in K}; QQ={k:np.zeros((2,8)) for k in('S','M','M3')}; LST=[]; BASE=[]
EE=np.arange(1.,9.01,.05); pE=np.exp(-EE/1.3); pE/=pE.sum()                      # injected: falling spectrum 1-9 MeV like the late one
def trace(a,sel,tof0,n,offs,flat,tfl):
    """trace on the axis 0..NL ns after the flash, mV relative to the pre-flash level; gaps of the zero suppression are filled with the line between block edges"""
    h=sel[tof0[sel]==0]
    if not len(h): return None,0
    h=h[0]; x=flat[offs[h]:offs[h]+n[h]]; base=np.median(x[max(0,tfl-9000):tfl-1000]); y=np.full(NL,np.nan,np.float32)
    for s in sel:
        z=(base-flat[offs[s]:offs[s]+n[s]])*G; i=tof0[s]-tfl; 
        if i>=NL or i+len(z)<=0: continue
        u=max(0,-i); v=min(len(z),NL-i); y[i+u:i+v]=z[u:v]
    m=np.isnan(y); e=np.flatnonzero(np.diff(m.astype(np.int8))); 
    if m.any():                                                                     # edges: median of 60 samples next to each gap
        st=e[~m[e]]; en=e[m[e]]+1; gx=[];gy=[]
        for i in st: gx.append(i); gy.append(np.median(y[max(0,i-60):i+1][~np.isnan(y[max(0,i-60):i+1])]))
        for i in en: k=y[i:i+60]; gx.append(i); gy.append(np.median(k[~np.isnan(k)]))
        o=np.argsort(gx); idx=np.flatnonzero(m); y[idx]=np.interp(idx,np.array(gx)[o],np.array(gy)[o]) if len(gx) else 0.
    return y,len(x)-tfl
def bl(y,c=200):
    k=len(y)//c; m=np.median(y[:k*c].reshape(k,c),1); return np.interp(np.arange(len(y)),(np.arange(k)+.5)*c,m).astype(np.float32)
def find(y,lo):
    q=y-bl(y); s=uniform_filter1d(q,3); pk,_=find_peaks(s,height=4.,prominence=4.,distance=8,wlen=240); pk=pk[pk>T1]; h=q[pk]; b=np.flatnonzero(h>lo); f=h.copy()
    if len(b): a,_=fit_multi(y,pk,pk[b],'PSS'); f[b]=np.where(np.isfinite(a),a,h[b])
    return pk,h,f
def fill(k,c,i,pk,h,f):
    for j,a in enumerate((h,f)): H[k][j,c,i]+=np.histogram2d(pk,a,[TB,MV])[0]
def save():
    np.savez_compressed(f'r_{r}.npz',TB=TB,MV=MV,LST=np.concatenate(LST),TK=np.array([x[:4] for x in TAB],float),TC=np.array([x[4] for x in TAB],'f4'),BASE=np.array(BASE),**{'H_'+k:v.astype('f4') for k,v in H.items()},**{'N_'+k:v for k,v in N.items()},**{'Q_'+k:v for k,v in QQ.items()})
nb=0
for p in fl:
    x=XF('root://eospublic.cern.ch/'+p); f=uproot.open(x); me=f['bunches'].arrays(['bunch','PulseIntensity'],library='np'); Q=dict(zip(me['bunch'].tolist(),me['PulseIntensity'].tolist())); T=f['blocks']; bb=T['bunch'].array(library='np'); st=np.r_[0,np.nonzero(np.diff(bb))[0]+1]; en=np.r_[st[1:],len(bb)]; keep={0:[],1:[]}
    for e0,e1 in zip(st,en):
        if nb>=MB: break
        a=T.arrays(['bunch','det','detn','tof0','n'],entry_start=e0,entry_stop=e1,library='np'); b=int(a['bunch'][0]); q=Q.get(b,np.nan)
        if r in(): pass
        det,dn,tof0,n=a['det'].astype(int),a['detn'].astype(int),a['tof0'].astype(np.int64),a['n'].astype(np.int64)
        sm=T['samples'].array(entry_start=e0,entry_stop=e1); flat=np.asarray(ak.flatten(sm)).astype(np.float32); offs=np.r_[0,np.cumsum(n)[:-1]]; k=np.nonzero((det==12)&(tof0==0))[0]
        if not len(k): continue
        z=flat[offs[k[0]]:offs[k[0]]+n[k[0]]]; z0=np.median(z[:5000]); tp=int(np.argmax(z-z0)); pa=(z[tp]-z0)*G
        if not np.isfinite(q) or q<1e11:
            if pa<130: continue
            q=-(pa)                                                                # not processed: intensity from the pick-up, later
        c=int(q>=6.5e12 or q<=-650); nb+=1; Y=[]; CC=np.zeros((8,2,2,NT))
        for i in range(8):
            d=4+i//2; sel=np.nonzero((det==d)&(dn==i%2+1))[0]; y,hl=(None,0) if not len(sel) else trace(a,sel,tof0,n,offs,flat,int(tp+C_FALLBACK[DET_NAMES[d]])); Y.append(y)
            if y is None: continue
            lo=float(sc.plastic_mV(2.2,BAR[i],run=r)); pk,h,g=find(y,lo); fill('S',c,i,pk,h,g); CC[i]=hc(c,i,pk,h,g); N['S'][c,i]+=1; QQ['S'][c,i]+=q; m=h>lo; LST.append(np.rec.fromarrays([np.full(m.sum(),b),np.full(m.sum(),i),pk[m],h[m],g[m]],names='b,bar,t,h,f')); BASE.append((b,c,i,hl)+tuple(np.median(y[int(u):int(u)+2000]) for u in(5e3,1e4,2e4,5e4,1e5,2e5,4e5)))
            if nb>14: continue
            t0=np.arange(T1+rg.uniform(300,3300),NL-400,3000)+rg.uniform(); ee=rg.choice(EE,len(t0),p=pE)+rg.uniform(0,.05,len(t0)); am=sc.plastic_mV(ee,BAR[i],run=r); yi=y.copy(); pre,post,tt,TT,_,_=tmpl()['PSS']
            for u,v in zip(t0,am): i0=int(u); w=i0-pre; yi[w:w+pre+post+1]+=v*np.interp(np.arange(-pre,post+1)-(u-i0),tt,TT,left=0,right=0)
            pk,h,g=find(yi,lo); fill('J',c,i,pk,h,g); fill('J0',c,i,t0,am,am)
        TAB.append((1,c,nb,q,CC)); keep[c].append((q,Y,CC,nb)); L=keep[c]
        if len(L)>=2:
            C2=np.zeros((8,2,2,NT)); C3=C2.copy()
            for i in range(8):
                if L[-1][1][i] is None or L[-2][1][i] is None: continue
                lo=float(sc.plastic_mV(2.2,BAR[i],run=r)); y=L[-1][1][i]+L[-2][1][i]; F=find(y,lo); fill('M',c,i,*F); C2[i]=hc(c,i,*F); N['M'][c,i]+=1; QQ['M'][c,i]+=L[-1][0]+L[-2][0]
                if len(L)>=3 and L[-3][1][i] is not None: y=y+L[-3][1][i]; F=find(y,lo); fill('M3',c,i,*F); C3[i]=hc(c,i,*F); N['M3'][c,i]+=1; QQ['M3'][c,i]+=sum(L[-w][0] for w in(1,2,3))
        if len(L)>=2: TAB.append((2,c,nb,L[-1][0]+L[-2][0],C2)); TAB.append((-2,c,nb,L[-1][0]+L[-2][0],L[-1][2]+L[-2][2]))
        if len(L)>=3: TAB.append((3,c,nb,sum(L[-w][0] for w in(1,2,3)),C3)); TAB.append((-3,c,nb,sum(L[-w][0] for w in(1,2,3)),sum(L[-w][2] for w in(1,2,3)))); L.pop(0)
        print(r,p[-9:-5],nb,b,c,f'{q:.3g}',f'{time.time()-T0:.0f}s',flush=True)
        if nb%4==0: save()
save(); print('done',N['S'][:,0],f'{time.time()-T0:.0f}s')
