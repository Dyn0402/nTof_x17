"""Q3/Q4: relativistic rise. Median ln charge per length against plastic energy, data (>= 25 ms, map + weather corrected, pointing and non-pointing), against Heed medians folded with the simulated energies at the gap."""
import pandas as pd,numpy as np
H='/media/dylan/data/x17/calorimetry/heed/'; Ts=[.3,.5,.75,1,1.5,2,3,4,6,8,12,16]; med=[np.median(np.log(np.load(f'{H}e-_{t:g}_th0.npz')['n_e'])) for t in Ts]; mu=np.median(np.log(np.load(H+'mu-_3000_th0.npz')['n_e'])); print(dict(zip(Ts,np.round(np.array(med)-med[7],3))),'mu',round(mu-med[7],3))
sim=pd.read_parquet('lever_sim_12B.parquet'); ED=[2.9,3.3,3.7,4.2,4.8,5.5,6.5,8,11]; sim['m']=np.interp(np.log(sim.ke0),np.log(Ts),med); s=sim.groupby(pd.cut(sim.E,ED),observed=True).m.mean()
M=pd.read_parquet('trkscint.parquet',columns=['arm','tag','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','Epl']); M=M[(M.t_since_flash_ns>25e6)]; M['l']=np.log((M.x_q_sum+M.y_q_sum)/np.sqrt(1+M.tanx**2+M.tany**2)); M['c']=((M.x_local+200)//8).astype(int)*100+((M.y_local+200)//8).astype(int); E=pd.read_csv('gain_env.csv')[['tag','arm','g']]; M=M.merge(E,on=['tag','arm']); 
M['h']=M.tanx-(M.arm.map({'A':-.02155,'C':-.11083})+M.arm.map({'A':.00392,'C':.00391})*M.x_local); out={'Heed x sim':s-s.iloc[2]}
for a in 'AC':
    gm=pd.read_csv(f'gainmap_{a}.csv').set_index('c').iloc[:,0]; d=M[M.arm==a]; d=d.assign(r=d.l-d.g-d.c.map(gm).fillna(0)); 
    for nm,q in (('point',d.h.abs()<.15),('far',d.h.abs()>.3)):
        g=d[q].groupby(pd.cut(d.Epl[q],ED),observed=True).r; md=g.median(); out[f'{a} {nm}']=md-(d[d.h.abs()<.15].groupby(pd.cut(d.Epl[d.h.abs()<.15],ED),observed=True).r.median().iloc[2]); out[f'{a} {nm} e']=1.25*g.std()/np.sqrt(g.size())
O=pd.DataFrame(out); print(O.round(4).to_string()); O.to_csv('rise.csv')
