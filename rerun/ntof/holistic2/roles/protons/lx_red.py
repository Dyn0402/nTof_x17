"""lx_red.py I N -- (lxplus) compact PKUP + SILI per run: all X17 runs, every 5th other EAR2 run of 2026. -> /tmp/dneff_protons/red/s_<run>.npz"""
import uproot,numpy as np,sys,os,re
I,N=int(sys.argv[1]),int(sys.argv[2]); D='/eos/experiment/ntof/processing/official/done/'; O='/tmp/dneff_protons/red/'; os.makedirs(O,exist_ok=True)
L=[]; 
for l in open('/tmp/dneff_done.txt'):
    m=re.search(r'run(22[2-4]\d{3})\.root',l)
    if m and int(l.split()[2])>3e7: L.append(int(m[1]))
L=sorted(set(L)); X=[r for r in L if 224269<=r<=224718]; Y=[r for r in L if r not in X][::5]; L=X+Y
if I==0: print(len(X),len(Y),flush=True)
for r in L[I::N]:
    fn=O+f's_{r}.npz'
    if os.path.exists(fn): continue
    try:
        t=uproot.open(D+f'run{r}.root'); k={a.split(';')[0] for a in t.keys()}
        if not {'PKUP','SILI'}<=k: print(r,'no tree',flush=True); continue
        p=t['PKUP'].arrays(['BunchNumber','PulseIntensity','psTime','time','date','amp','area','area_0','fwhm','PSpulse','lsaCycle','user','tof','satuflag'],library='np')
        if (p['PulseIntensity']>1e12).sum()<150: print(r,'few',flush=True); continue
        s=t['SILI'].arrays(['BunchNumber','detn','tof','amp','satuflag'],library='np',filter_name=None); q=s['amp']>3000
        d=t['DAQsettings'].arrays(['detectorName','detectorNumber','fullScalemV'],library='pd') ; g=[float(d.fullScalemV[(d.detectorName==a)].mean()) for a in('PKUP','SILI')]
        np.savez_compressed(fn+'.tmp.npz',b=s['BunchNumber'][q].astype('i4'),d=s['detn'][q].astype('u1'),t=s['tof'][q].astype('f4'),a=np.clip(s['amp'][q],0,65535).astype('u2'),fs=np.array(g),**{'P_'+a:v for a,v in p.items()}); os.rename(fn+'.tmp.npz',fn); print(r,q.sum(),flush=True)
    except Exception as e: print(r,'ERR',str(e)[:100],flush=True)
print('DONE',flush=True)
