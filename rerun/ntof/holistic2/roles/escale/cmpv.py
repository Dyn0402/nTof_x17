import pandas as pd,glob,os
H='/media/ucla/work/ntof_pass2/holistic2/escale/'; pd.set_option('display.width',250); D={os.path.basename(f)[6:-4]:pd.read_csv(f).set_index('bar') for f in sorted(glob.glob(H+'joint_*.csv')) if 'b12lo' not in f}
for q in('chi2','x_b12','x_mu','x_gs','Nb','fcapt','g_src','k','c','a','mV0.5','mV1','mV3.5','mV8','edge_MeV'): print(q); print(pd.DataFrame({k:d[q] if q in d else None for k,d in D.items()}).T.round(3).to_string())
