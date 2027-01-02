"""match.py RUN -- pulse by pulse: amplitude of the n_TOF PSA over my fitted amplitude and over my height, against time, per bar (pulses 3-7 MeV in mine). Also the fraction found by both."""
import sys; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); from common import *
r=int(sys.argv[1]); z=np.load(f'r_{r}.npz'); A=z['LST']; e=ev(r); f=uproot.open(XF('root://eospublic.cern.ch/'+url(r)[0]))['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); ub=np.sort(f['BunchNumber'][f['PulseIntensity']>1e11])[:len(e['Q'])]; L=e['L']; bn=ub[L['b']]; W=TB[::2]; out={}
for i,b in enumerate(BAR):
    a=A[A['bar']==i]; p=L[L['bar']==i]; pb=bn[L['bar']==i]; s=np.isin(pb,np.unique(a['b'])); p=p[s]; pb=pb[s]; ka=a['b']*1e9+a['t']; kp=pb*1e9+p['t']; o=np.argsort(kp); kp=kp[o]; p=p[o]; oa=np.argsort(ka); ka=ka[oa]; a=a[oa]
    j=np.clip(np.searchsorted(kp,ka),1,len(kp)-1); dd=[kp[j]-ka,kp[j-1]-ka]; d=np.where(np.abs(dd[0])<np.abs(dd[1]),dd[0],dd[1]); h,x=np.histogram(d,np.arange(-60,61,1)); c=x[h.argmax()]+.5; kk=kp-c; j=np.clip(np.searchsorted(kk,ka),1,len(kk)-1); j=np.where(np.abs(kk[j]-ka)<np.abs(kk[j-1]-ka),j,j-1); ok=np.abs(kk[j]-ka)<15
    Em=sc.plastic_MeV(a['f'].astype(float),b,run=r)[0]; h_=(Em>3)&(Em<7); ti=np.digitize(a['t']/1e3,W)-1; q=[]
    for k in range(len(W)-1): m=h_&(ti==k); q.append((m.sum(),ok[m].mean() if m.any() else np.nan,np.median((p['mV'][j]/a['f'])[m&ok]) if (m&ok).sum()>4 else np.nan,np.median((p['mV'][j]/a['h'])[m&ok]) if (m&ok).sum()>4 else np.nan))
    out[b]=np.array(q); print(b,'offset',c)
for nm,c in(('n',0),('matched',1),('PSA/fit',2),('PSA/height',3)): print(nm); print(pd.DataFrame({b:out[b][:,c] for b in BAR},index=W[:-1].round(0)).iloc[:11].round(3).to_string())
