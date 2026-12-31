"""dream.py -- (a) scale without the supply: DREAM run_6 (no target, Ar/CF4/iso) and strip 32; share of charge from the amplification gap; saturation; A/C"""
import numpy as np,pandas as pd,json
e=1.602e-19
print('DREAM run_6, A at 415 V, no target, dedicated: 1.6-2.2e7 (FINDINGS) against supply 170/1.32/1.54 nC /2.5e4 =',round(170e-9/1.32/1.54/2.5e4/e/1e6,1),'e6')
Q=170e-9/1.32
strip=668e-12/.85*2*465
print('strip 32 (dedicated, if every strip had its charge): total nC',strip*1e9,'against supply 170*7.1/8.5.. ratio',strip/170e-9)
al=np.log(2.5e4)/150e-4 # /cm
print('ionisation in the 150 um gap: share of charge = (1/(alpha*30 mm)) =',1/(al*3.0))
for lab,n in(('A',Q/2.5e4/e),('C',121e-9/1.34/2.3e4/e)): print(lab,n/1e6)
# space charge: avalanche ions per cm2 against field
d=Q/(40*40); print('avalanche charge per cm2 nC',d*1e9,'field step sigma/(2eps) V/cm if all ions stay at once',d*1e4/8.85e-12/2/100,'ion transit ~150 ns, flash 350+700 ns')
R=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/charge_configs/results/flash_charge_all_subruns.csv'); R['rn']=R.run.str.extract(r'_(\d+)').astype(int)
q=R[(R.quality.isin(['ok','detrended']))&(R.gas.str.contains('90/10'))&(R.target=='3He')&(R.n_pulses>=60)]
print(q.groupby(['det',(q.resist_v/10).round()*10]).q_per_1e12p_nc.agg(['median','size']).unstack(0).round(2).to_string())
s=R[R.quality.isin(['ok','detrended'])&(R.rn>74)&(R.n_pulses>=60)]; m=s.groupby('det').resist_v.transform('median'); s=s[(s.resist_v-m).abs()<1.2]
for a,x in s.groupby('det'):
    print(a,'V',x.resist_v.median(),'d ln(q per p)/d ln(p per pulse) %.2f'%np.polyfit(np.log(x.mean_e10_per_pulse),np.log(x.q_per_1e12p_nc),1)[0],'n',len(x))
