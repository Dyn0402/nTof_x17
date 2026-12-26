"""scsum.py -- same-chamber pair fractions: present output, r4 with the gate fixed, r4 also without absorbed X-rays and noise corners. -> scsum.csv"""
import pandas as pd,os
B='/media/dylan/data/x17/holistic2/redo/'; D={'present':'/media/ucla/work/ntof_pass2/ana','r4':B+'ana_r4','r4_no_points':B+'ana_r4np'}; O=[]
for k,d in D.items():
    f=d+'/same_chamber/cmp_pass1/cmp_tof_fit.csv'
    if os.path.exists(f):
        t=pd.read_csv(f); t.insert(0,'set',k); O.append(t)
    for a in 'AC':
        g=d+f'/same_chamber_late/pass1_{a}/vertex_excess.csv'
        if os.path.exists(g): v=pd.read_csv(g).iloc[0]; print(k,a,'late real',int(v.n_real),'vertex',int(v.k_real),'expected %.0f'%(v.k_real-v.excess_pairs),'excess %.0f'%v.excess_pairs,'sigma %.2f'%v.excess_sigma)
O=pd.concat(O); print(O.round(5).to_string()); O.to_csv('scsum.csv',index=False)
