# kw on the pass-1 golden bundles vs the gap disagreement of Paper I (v_ang*T / geometric), and rho_s from D_RC.
gap_in = dict(A=28.08,B=31.12,C=28.0,D=29.44,E=30.48)          # rerun/calib/physics_inputs.json (timing-free; C adopted)
gap_vT = dict(A=28.40,B=31.45,C=29.44,D=29.38,E=29.54)         # rerun/paper1_gap/audit/gaps_all/gaps_summary.csv (stack)
kw = dict(A=(1.0368,1.0149),B=(0.9796,0.9782),C=(1.0754,1.0800),D=(0.9999,1.0094),E=(0.9327,0.9609))  # EOS Analysis_pass1 golden w0kw.json
v = dict(A=35.8,B=39.3,C=24.17,D=36.8,E=33.0)
D = dict(A=3.82,B=5.125,C=4.5625,D=6.84,E=2.2)                 # 1e-4 mm2/ns, bundles
print("ch  kw_x  kw_y  kw_mean  gap_in*kw  gap_vT  vT/gap_in  v*kw")
for c in 'ABCDE':
    m=sum(kw[c])/2
    print(f"{c}  {kw[c][0]:.3f} {kw[c][1]:.3f} {m:.3f}   {gap_in[c]*m:5.2f}   {gap_vT[c]:5.2f}   {gap_vT[c]/gap_in[c]:.3f}   {v[c]*m:5.1f}")
K486=13.87; Dsheet=15.53   # 1e-4 mm2/ns at 1 MOhm/sq: k_486.txt (strip solve) and 1/(rho c'), c'=0.6437 uF/m2
print("ch  D_RC  rho(K=13.87)  rho(sheet 15.53)")
for c in 'ABCDE':
    print(f"{c}  {D[c]:.2f}   {K486/D[c]:.2f}   {Dsheet/D[c]:.2f}")
import numpy as np
a=np.array([sum(kw[c])/2 for c in 'ABCDE']); b=np.array([gap_vT[c]/gap_in[c] for c in 'ABCDE'])
print("corr", np.corrcoef(a,b)[0,1], "diff", a-b)
