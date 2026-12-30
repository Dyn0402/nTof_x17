import pandas as pd,numpy as np,glob
d=pd.concat([pd.read_csv(f) for f in glob.glob('fit_*.csv')]); d['ear1']=(d.turn+180)%360
# Geant4 captures and tracks per capture from the ray value, through the two Geant4 places of absnum (R 1.165 -> track factor 1.405, .62 -> .685)
k=np.log(1.405/.685)/np.log(1.165/.623); d['ratio']=1.543/(1.405*(d.R/1.165)**k); L=pd.read_csv('../axes/angle_likelihood.csv'); L['ear1']=(L.angle+180)%360; L=L.sort_values('ear1')
o=d.pivot(index='ear1',columns='use',values=['chi2','ratio','y12','lnerr']); o.columns=[f'{a}|{b}' for a,b in o.columns]; o=o.reset_index(); o['pos']=np.interp(o.ear1,L.ear1,L.m2lnL,period=360)
o['c_shape']=o['chi2|t+r']-o['chi2|t+r'].min(); o['c_pos']=o.pos-o.pos.min()
# common errors: tracks .16 (data and efficiency) with the place error of the fit; 12B .24 with its place error ~.15
o['c_rate']=np.log(o['ratio|t+r'])**2/(.16**2+o['lnerr|t+r']**2); o['c_b12']=np.log(o['y12|t+r'])**2/(.24**2+.15**2); o['sum']=o[['c_shape','c_pos','c_rate','c_b12']].sum(axis=1); o['d']=o['sum']-o['sum'].min()
print('power',k); print(o[['ear1','chi2|t','chi2|t+r','ratio|t+r','ratio|t+r+x','lnerr|t+r','y12|t+r','c_shape','c_pos','c_rate','c_b12','d']].round(2).to_string()); o.to_csv('scan.csv',index=False)
