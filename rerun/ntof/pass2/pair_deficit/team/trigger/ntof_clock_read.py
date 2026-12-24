"""Emulated trigger from the n_TOF scintillator trees themselves (no DREAM, no DREAM dead time, no N93B gate). run, n bunches -> ntofclock_<run>.npz (t_ms, arm, bunch)"""
import sys,xio,uproot,numpy as np,time
r=sys.argv[1]; NB=int(sys.argv[2]); f=uproot.open(xio.XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root'))
WT=[26.,35.,38.,37.]; PT=[112.,136.,151.,130.]; mV=.0306; out=[]; pin=None
def rd(tree):
    t=f[tree]; e=int(t.num_entries*1.3*NB/f['PKUP'].num_entries); a=t.arrays(['BunchNumber','detn','tof','tflash','amp'],library='np',entry_stop=e); b=a['BunchNumber']; u=np.unique(b)[:NB]; k=np.isin(b,u); a={q:v[k] for q,v in a.items()}; print(tree,len(b),len(np.unique(b)),flush=True); b=b[k]; return b,a['detn'],a['tof']-a['tflash'],a['amp']*mV,a['tof']
for i,a in enumerate('ABCD'):
    t0=time.time(); b,dn,t,m,tof=rd('WAL'+a); pb,pd_,pt,pm,ptof=rd('PSS'+a); k=pm>=PT[i]; key=lambda b,t: b.astype('f8')*1e9+t
    pk=np.sort(key(pb[k],ptof[k])); W=[]
    for g in range(4):
        x=dn==2*g+1; y=dn==2*g+2; kx=key(b[x],tof[x]); o=np.argsort(kx); kx=kx[o]; ax=m[x][o]; ky=key(b[y],tof[y]); o=np.argsort(ky); ky=ky[o]; ay=m[y][o]
        j=np.clip(np.searchsorted(ky,kx),1,len(ky)-1); j=np.where(np.abs(ky[j]-kx)<np.abs(ky[j-1]-kx),j,j-1); ok=(np.abs(ky[j]-kx)<60)&(ax+ay[j]>=WT[i]); W.append(kx[ok])
    W=np.sort(np.concatenate(W)); W=W[np.r_[True,np.diff(W)>200]]; j=np.clip(np.searchsorted(pk,W),1,len(pk)-1); d=np.where(np.abs(pk[j]-W)<np.abs(pk[j-1]-W),pk[j]-W,pk[j-1]-W)
    h=np.histogram(d[np.abs(d)<1000],np.arange(-1000,1001,100))[0]; print(a,len(np.unique(b)),'plastic-wall dt hist',h,f'{time.time()-t0:.0f}s',flush=True); pk0=np.median(d[np.abs(d)<600]); ok=np.abs(d-pk0)<100
    out.append(np.c_[(W%1e9)[ok]/1e6,np.full(ok.sum(),i),W[ok]//1e9]); nb=len(np.unique(b))
np.savez(f'ntofclock_{r}.npz',X=np.concatenate(out),nb=nb)
X=np.concatenate(out); print('tmax',X[:,0].max(),'per bunch',len(X)/nb)
