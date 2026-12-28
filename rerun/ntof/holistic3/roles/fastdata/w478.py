"""w478.py -- 478 keV gammas of 10B(n,a) in the SiPM walls (linear in pulse size, unlike the plastics): counts per channel end in the B4C runs minus 3He, 1-20 ms, against the full-absorption Geant4 of role early (56 % -> 94 % line) -> printed"""
import numpy as np
D='/media/ucla/work/ntof_pass2/holistic/early/d/'
def load(rs):
    H={};q=0
    for r in rs:
        z=np.load(f'{D}e_{r}.npz'); q+=z['bunches'][:,1].sum()/7e12
        for k in z.files:
            if k.startswith('H_WAL'): H[k]=H.get(k,0)+z[k].sum(0)
    return {k:v/q for k,v in H.items()},z['TE'],z['AE']
B,TE,AE=load([224450,224451,224452,224453,224454]); H,_,_=load([224456,224457,224462,224464,224467]); i,j=np.searchsorted(TE,[.99,19.9]); from ntof_calorimetry import scint_cal as S
MC={'A':[1408,1950,2081,1928]}
print('ch  counts/pulse/end above x MeV (single end taken as half the sum scale), B4C-3He')
tot={}
for x in(.12,.15,.2,.25,.3,.35):
    row=[]
    for a in 'ABCD':
        for g in range(4):
            n=0
            for e in(1,2):
                h=(B[f'H_WAL{a}{2*g+e}']-H[f'H_WAL{a}{2*g+e}'])[i:j].sum(0); k=S.W.k[f'{a}{g+1}']/2; c=np.r_[0,np.cumsum(h[::-1])]; n+=np.interp(np.log(x*k),np.log(AE),c[::-1])/2
            row.append(n)
    print(x,np.round(row).astype(int).tolist(),'mean',round(np.mean(row)))
