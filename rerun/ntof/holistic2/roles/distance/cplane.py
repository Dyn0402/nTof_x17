"""Effective plane of the reconstructed position p0, from digitised muons with known truth: p0 - mesh position = const + c * tan_true.
c > 0: p0 lies c mm further along the drift (towards the cathode) if tan = d(strip)/d(depth)."""
import numpy as np,pandas as pd,glob
B='/media/ucla/work/ntof_pass2/g4_sim/'
fs={'A pass2':B+'muons_A_pass2.parquet','C pass2':B+'muons_C_pass2.parquet','A is2':'/media/dylan/data/x17/ntof_cosmics/g4_digi/muons_A_is2.parquet','A steep':'/media/dylan/data/x17/ntof_cosmics/g4_digi/steep_A_is2_tm1.2.parquet'}
H=199.29
for k,f in fs.items():
    d=pd.read_parquet(f)
    for v,u,t in (('x','u_mesh','tan_u'),('y','v_mesh','tan_v')):
        best=None
        for sg in (1,-1):
            r=(d[v+'_p0']-H)*sg-d[u]; m=np.abs(r)<15
            if best is None or m.sum()>best[1].sum(): best=(sg,m,r)
        sg,m,r=best; T=d[t]
        st=np.sign(np.corrcoef(d[v+'_tan_theta'][m],T[m])[0,1])
        for lab,c in (('all',abs(T)<9),('other view steep',abs(d['tan_v' if v=='x' else 'tan_u'])>.4)):
            if (m&c).sum()<60: continue
            q=m&c&d[v+'_tan_theta'].notna()&(abs(T)<.6)
            rr=r[q]; 
            for _ in range(6):
                p=np.polyfit(T[q],r[q],1); s=r[q]-np.polyval(p,T[q]); sd=1.4826*np.median(abs(s)); q=q&(abs(r-np.polyval(p,T))<4*sd)
            e=sd/np.sqrt(q.sum())/T[q].std()
            print(f'{k:8s} {v} {lab:17s} n={q.sum():5d} dp0/dtan_true={p[0]:+.2f}+-{e:.2f} mm  const {p[1]:+.2f}  sig {sd:.2f}  sign(p0,u)={sg} sign(rec tan,true tan)={st:+.0f} t0med {d[v+"_t0"][q].median():.1f}')
