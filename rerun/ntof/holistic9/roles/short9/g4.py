import numpy as np,pandas as pd,glob
from ntof_calorimetry import scint_cal as sc
V=pd.concat([pd.read_csv(f)[['vol','name','tag','mat']].drop_duplicates() for f in glob.glob('/media/ucla/work/ntof_pass2/holistic3/room/eos/nplate/nph_*_00[0-9]_tally.csv.gz')]).drop_duplicates('vol').set_index('vol')
rng=np.random.default_rng(5); A='DBAC'
def obs(d,kw=1.,kb=1.,nr=8):
    """returns n-by-window counts, smeared, weights, wall scale kw, bar scale kb"""
    O={k:np.zeros(len(d)) for k in('w5','w3','b1','b14')}; w3=[]
    a=d.arm.to_numpy()
    for r in range(nr):
        for g in range(4):
            E=d[f'g{g}'].to_numpy(float); m=np.zeros(len(d))
            for i in range(4): k=(a==i)&(E>0); m[k]=sc.smear_wall_mV(E[k],f'{A[i]}{g+1}',rng)/sc.W.k[f'{A[i]}{g+1}']*kw
            O['w5']+=((m>=.5)&(m<1.2))/nr; O['w3']+=((m>=.3)&(m<2))/nr
        for g in range(2):
            E=d[f'p{g}'].to_numpy(float); m=np.zeros(len(d))
            for i in range(4): k=(a==i)&(E>0); m[k]=sc.plastic_MeV(sc.smear_mV(E[k],f'{A[i]}{g+1}',rng,period='prod'),f'{A[i]}{g+1}',period='prod')[0]*kb
            O['b1']+=((m>=1)&(m<3))/nr; O['b14']+=((m>=1.4)&(m<2))/nr
    return O
if __name__=='__main__':
    d=pd.read_parquet('../../holistic5/chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])]; print('Z',d.groupby('Z').w.sum())
    for kw in(1,.95,.9,1.05):
        O=obs(d,kw=kw,kb=kw); print('scale',kw,{k:(round((v*d.w).sum()),round(np.sqrt((v*d.w**2).sum()))) for k,v in O.items()},'x .96x.86:',{k:round((v*d.w).sum()*.96*.86) for k,v in O.items()})
    O=obs(d); d=d.assign(**O,name=d.vol.map(V.name)); g=d.groupby(['Z','name'])[['w5','b1']].apply(lambda x:(x.mul(d.loc[x.index].w,axis=0)).sum()); print(g.sort_values('w5',ascending=False).head(25).round(1))
