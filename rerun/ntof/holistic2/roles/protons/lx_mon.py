"""lx_mon.py -- (lxplus) counts per 7e12 recorded protons of SILI, MGAS and PPAC in 1.4-13.3 ms and .14-1.4 ms, per detector number, 2021 flux and profile runs -> mon21.csv"""
import uproot,numpy as np,os
B='/eos/experiment/ntof/data/rootfiles/2021/ear2/run%d.root'; out=open('/tmp/dneff_protons/mon21.csv','w'); out.write('run,date,npulse,PI,det,n,win,counts,a50\n')
for r in [211790,211805,211815,211828,211838,211844,211847,211848]+list(range(212371,212470,3)):
    if not os.path.exists(B%r): continue
    try:
        t=uproot.open(B%r); k={a.split(';')[0] for a in t.keys()}; p=t['PKUP'].arrays(['BunchNumber','PulseIntensity','date'],library='np'); u,ix=np.unique(p['BunchNumber'],return_index=True); PI=p['PulseIntensity'][ix].astype(float); g=PI>1e12
        if g.sum()<100: continue
        P=PI[g].sum()/7e12
        for d in('SILI','MGAS','PPAC'):
            if d not in k: continue
            x=t[d].arrays(['BunchNumber','detn','tof','amp'],library='np',entry_stop=60000000); ok=np.isin(x['BunchNumber'],u[g])
            for n in np.unique(x['detn']):
                q=ok&(x['detn']==n); a=x['amp'][q]; T=x['tof'][q]
                for w,(lo,hi) in dict(th=(4.32e6,13.3e6),ep=(1.37e6,4.32e6),ev=(1.4e5,1.37e6)).items():
                    m=(T>lo)&(T<hi); 
                    if m.sum()<200: continue
                    a50=np.percentile(a[m],50); out.write(f"{r},{p['date'][0]},{g.sum()},{PI[g].mean()/1e12:.2f},{d},{n},{w},{m.sum()/P:.4f},{a50:.0f}\n")
        out.flush(); print(r,flush=True)
    except Exception as e: print(r,'ERR',str(e)[:80],flush=True)
print('DONE')
