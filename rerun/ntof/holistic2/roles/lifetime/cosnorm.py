"""cosnorm.py -- cosmic rate inside beam windows from E > 13 MeV (no 12B) against beam-off, per bar and time slice -> cosnorm.csv"""
from fit import *
d=data(); nb=(d.R.nb0+d.R.nb1).sum(); rows=[]
for lab,b in [('all',slice(None))]+[('ABCD'[i//2]+str(i%2+1),[i]) for i in range(8)]:
    for E in((13.,16.),(16.,99.),(13.,99.)):
        r=dict(bar=lab,E=f'{E[0]:.0f}-{E[1]:.0f}')
        for a,z in((12,20),(20,30),(30,45),(45,79),(25,79)):
            g=get(E,bars=b,t0=a,t1=z); r[f'{a}-{z}']=g['n'].sum()/g['cos'].sum(); r[f'e{a}-{z}']=(g['n'].sum())**.5/g['cos'].sum()
        r['e_off']=g['ecos']; rows.append(r)
R=pd.DataFrame(rows); R.to_csv('cosnorm.csv',index=False); print(R.round(3).to_string())
z=pd.read_parquet('zero.parquet'); z=z[(z[[f'e{j}' for j in range(15)]].sum(axis=1)<=12)]; n=len(z); o=d.O.sum((0,1))/d.Toff; print('windows without protons in beam runs / beam-off, per energy bin',n,[f'{z[f"e{j}"].sum()/n/.08/o[j]:.2f}+-{max(z[f"e{j}"].sum(),1)**.5/n/.08/o[j]:.2f}' for j in range(15)]); lo=z[[f'e{j}' for j in range(1,6)]].sum().sum(); print('3.3-7.5:',z[[f'e{j}' for j in range(0,6)]].sum().sum()/n/.08/o[:6].sum(),'+-',z[[f'e{j}' for j in range(0,6)]].sum().sum()**.5/n/.08/o[:6].sum(),'Hz off',o[:6].sum(),'H',z[[f'e{j}' for j in range(8,13)]].sum().sum()/n/.08/o[8:13].sum(),o[8:13].sum())
