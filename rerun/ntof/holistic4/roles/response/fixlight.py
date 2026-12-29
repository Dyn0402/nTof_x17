"""fixlight.py -- is the bend at fixed light (scintillator, or photons on the tube) or at fixed tube pulse height? Both without the voltage exponent beta, so both have the same number of parameters. -> fixlight.csv"""
from s4 import *; O=[]
for b in BARS:
    T=pd.concat([tab(224466,b),tab(224489,b)],ignore_index=True); r={m:fit2(T,m,'S',False)['chi2'] for m in('tube','light','digi')}; O.append(dict(bar=b,**r)); print(O[-1],flush=True)
pd.DataFrame(O).to_csv('fixlight.csv',index=False)
