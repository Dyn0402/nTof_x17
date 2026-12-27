"""lx_red21.py I N -- (lxplus) as lx_red.py for data/rootfiles/<year>/ear2: 2021 all runs with SILI, 2022-2025 a sample of 25 per year. Keeps SILI amplitude > 1 % of 65535 so that other gains survive. -> red21/s_<run>.npz"""
import uproot,numpy as np,sys,os,glob
I,N=int(sys.argv[1]),int(sys.argv[2]); O='/tmp/dneff_protons/red21/'; os.makedirs(O,exist_ok=True); B='/eos/experiment/ntof/data/rootfiles/'
L=[]
for y in (2021,2022,2023,2024,2025):
    f=sorted(glob.glob(B+f'{y}/ear2/run*.root')); f=[x for x in f if 3e7<os.path.getsize(x)<2.5e9]
    L+= f if y==2021 else f[len(f)//50::max(1,len(f)//25)]
if I==0: print(len(L),flush=True)
for fn in L[I::N]:
    r=int(fn[-11:-5]); o=O+f's_{r}.npz'
    if os.path.exists(o): continue
    try:
        t=uproot.open(fn); k={a.split(';')[0] for a in t.keys()}
        if 'SILI' not in k or 'PKUP' not in k: print(r,'no tree',sorted(k)[:12],flush=True); continue
        p=t['PKUP'].arrays(['BunchNumber','PulseIntensity',*(['psTime'] if 'psTime' in t['PKUP'].keys() else []),'time','date','amp','area','area_0','fwhm','PSpulse','tof','satuflag'],library='np')
        if (p['PulseIntensity']>1e12).sum()<100: print(r,'few',flush=True); continue
        s=t['SILI'].arrays(['BunchNumber','detn','tof','amp'],library='np'); q=s['amp']>655
        try: d=t['DAQsettings'].arrays(['detectorName','fullScalemV'],library='pd'); g=[float(d.fullScalemV[(d.detectorName==a)].mean()) for a in('PKUP','SILI')]
        except Exception: g=[np.nan,np.nan]
        np.savez_compressed(o+'.tmp.npz',b=s['BunchNumber'][q].astype('i4'),d=s['detn'][q].astype('u1'),t=s['tof'][q].astype('f4'),a=np.clip(s['amp'][q],0,65535).astype('u2'),fs=np.array(g),**{'P_'+a:v for a,v in p.items()}); os.rename(o+'.tmp.npz',o); print(r,q.sum(),flush=True)
    except Exception as e: print(r,'ERR',str(e)[:120],flush=True)
print('DONE',flush=True)
