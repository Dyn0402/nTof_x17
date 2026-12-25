"""reduce_trg.py <n_TOF run> [max bunches] -- emulated trigger candidates from the full n_TOF pulse trees (no DREAM, no DREAM dead time).
Seed: a plastic pulse >= 0.6 x the arm's hardware edge (the two bars within 100 ns are one seed), t >= 1 ms after the flash (beam-off: the whole 80 ms window).
Wall channels, other bar and liquid: the largest pulse within +-50 ns of the measured mean offset.  Kept when a wall group (top+bottom) >= 0.6 x edge.
ctl=1: the same with the wall window shifted by +3 us (accidentals).  mV = amp*0.0306.  Windows of 80 ms, one row per arm and seed.  -> trg/<run>.parquet, trg/<run>_b.parquet (bunches, intensity)"""
import sys,os,time,numpy as np,pandas as pd,uproot,xf2 as xio
r=sys.argv[1]; NB=int(sys.argv[2]) if len(sys.argv)>2 else 10**9; WT=[26.,35.,38.,37.]; PT=[112.,136.,151.,130.]; mV=.0306; S=1e8
X=xio.XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root'); f=uproot.open(X); t0=time.time()
ix=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); bn=np.sort(ix['BunchNumber'])[:NB]; off=ix['PulseIntensity'].max()<1e11
T={d+a:f[d+a] for d in('WAL','PSS','LIQ') for a in 'ABCD'}; B={}
for k,t in T.items(): xio.pre(X,t,['BunchNumber'],0,t.num_entries); B[k]=t['BunchNumber'].array(library='np')
print(r,'beam-off' if off else 'beam',len(bn),f'{time.time()-t0:.0f}s',flush=True)
def rd(k,b0,b1):
    i,j=np.searchsorted(B[k],[b0,b1]); xio.pre(X,T[k],['tof','tflash','amp','detn','satuflag'],i,j); a=T[k].arrays(['tof','tflash','amp','detn','satuflag'],library='np',entry_start=i,entry_stop=j); b=B[k][i:j]; t=a['tof']-(0 if off else a['tflash']); s=np.ones(len(b),bool) if off else t>9.5e5
    key=(b[s]-b0)*S+a['tof'][s]; o=np.argsort(key,kind='stable'); return key[o],a['amp'][s][o]*mV,a['detn'][s][o],a['satuflag'][s][o],t[s][o]
def near(key,amp,x,c,h=50.):
    """largest pulse of (key,amp) within c+-h of each x"""
    lo=np.searchsorted(key,x+c-h); hi=np.searchsorted(key,x+c+h); m=np.zeros(len(x),'f4')
    for n in range(4):
        k=lo+n<hi; m[k]=np.maximum(m[k],amp[(lo+n)[k]])
    return m
def peak(key,x):
    j=np.clip(np.searchsorted(key,x-600),0,len(key)-1); d=[]
    for n in range(3): q=np.clip(j+n,0,len(key)-1); d.append(key[q]-x)
    d=np.concatenate(d); d=d[abs(d)<600]; h,e=np.histogram(d,np.arange(-600,601,20)); c=e[h.argmax()]+10; return np.median(d[abs(d-c)<30])
O=[];off_={}
STEP=600 if off else 120
for s in range(0,len(bn),STEP):
    b0=bn[s]; b1=(bn[s+STEP] if s+STEP<len(bn) else bn[-1]+1)
    for i,a in enumerate('ABCD'):
        pk,pa,pd_,ps,pt=rd('PSS'+a,b0,b1); wk,wa,wd,ws,_=rd('WAL'+a,b0,b1); lk,la,ld,ls,_=rd('LIQ'+a,b0,b1)
        k=pa>=.6*PT[i]; x=pk[k]; xa=pa[k]; xt=pt[k]; xd=pd_[k]; first=np.r_[True,np.diff(x)>100]; x=x[first]; xt=xt[first]
        W=[(wk[wd==c],wa[wd==c]) for c in range(1,9)]
        if a not in off_: off_[a]=([peak(q[0],x) if len(q[0])>50 else 0. for q in W],peak(lk,x) if len(lk)>50 else 0.); print(a,'offsets wall',np.round(off_[a][0]),'liq',round(off_[a][1]),flush=True)
        ow,ol=off_[a]
        for ctl,sh in ((0,0.),(1,3000.)):
            w=np.stack([near(*q,x+sh,c) for q,c in zip(W,ow)],1); g=np.where((w[:,::2]>0)&(w[:,1::2]>0),w[:,::2]+w[:,1::2],0); z=g.max(1)>=.6*WT[i]
            if not z.any(): continue
            d=pd.DataFrame(w[z],columns=[f'w{c}' for c in range(1,9)]); y=x[z]
            for c in(1,2): d[f'p{c}']=near(pk[pd_==c],pa[pd_==c],y,50.,60.); d[f's{c}']=near(pk[pd_==c],ps[pd_==c].astype('f4'),y,50.,60.).astype('i1')
            d['l']=near(lk,la,y,ol); d['t']=(xt[z]/1e6).astype('f4'); d['arm']=np.int8(i); d['ctl']=np.int8(ctl); d['bunch']=(b0+(y//S)).astype('i4'); d['key']=y%S; O.append(d)
    if s%(STEP*5)==0: print(s,f'{time.time()-t0:.0f}s',sum(map(len,O)),flush=True)
D=pd.concat(O,ignore_index=True); D['run']=int(r); D.to_parquet(f'trg/{r}.parquet',index=False); pd.DataFrame(dict(bunch=ix['BunchNumber'],q=ix['PulseIntensity']))[lambda z:z.bunch.isin(bn)].to_parquet(f'trg/{r}_b.parquet',index=False); print('done',len(D),f'{time.time()-t0:.0f}s')
