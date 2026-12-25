"""tshape.py [prefix] -- arrival-time shape of hydrogen captures in walls+plastics (= any thin 1/v absorber there) and of neutron captures at large, against the flux shape and 1/v, normalised 1-79 ms -> tshape.csv"""
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,'../yields'); from lib import shape
B=2**np.arange(0,6.51,.5); p=sys.argv[1:]; O={}
for a in p:
    k,pre=a.split('='); c=pd.concat([pd.read_csv(f,keep_default_na=False) for f in glob.glob(pre+'_tally.csv')])
    for nm,m in dict(counters=c.vol.isin(['PlasticScint','BackScintL','BackScintR'])&(c.proc=='nCapture'),scattered=c.first_vol.isin(['He3Cap_CFRP','He3Cap_Al'])&~c.vol.str.startswith('He3')).items():
        h=np.array([c[m&(c.log2t==x)].n.sum() for x in np.arange(0,6.5,.5)],float); O[f'{k} {nm}']=h/h.sum(); O[f'{k} {nm} err']=h**.5/h.sum()
for nm,k,d in(('flux shape',0,0),('flux shape, d=0.12',0,.12),('1/v',.5,0)): h=shape(B/(1+d),k); O[nm]=h/h.sum()
T=pd.DataFrame(O,index=[f'{x:.1f}' for x in B[:-1]]); T.index.name='t_ms'; T.to_csv('tshape.csv'); print(T.round(3).to_string())
t=np.sqrt(B[1:]*B[:-1]); print({k:round(float((v*t).sum()),2) for k,v in O.items() if 'err' not in k})
