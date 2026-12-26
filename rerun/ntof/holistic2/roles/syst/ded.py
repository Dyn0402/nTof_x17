"""ded.py -- is the higher tracked fraction in dedicated pulses only the smaller cosmic share?  (measured cosmic rates of stab.py, share of cosmics among tracks from far/budget.csv). -> stdout"""
import pandas as pd,numpy as np
r=pd.read_csv('stab_run.csv'); r=r[(r.run>=84)&r.split.isin(['ded','par'])]
C=dict(A=5.89,B=5.90,C=5.97,D=5.70); b=pd.read_parquet('cache/bunch.parquet'); b['run_n']=b.ntof_run
s=pd.read_csv('stab_split.csv'); bud=pd.read_csv('../far/budget.csv'); 
for a in 'ACD':
    cs=C[a]*.046; L=r[(r.q=='late triggers per 7e12 p')&(r.arm==a)]; ct=bud[(bud.arm==a)&(bud.source=='cosmics')].share.iloc[0]/100
    T=r[(r.q=='tracked per own trigger')&(r.arm==a)]; out={}
    for k in('ded','par'):
        l=L[L.split==k]; w=1/l.e**2; y=(l.y*w).sum()/w.sum(); I={'ded':b.I[b.I>550].mean(),'par':b.I[b.I<=550].mean()}[k]*1e10/7e12; f=cs/(y*I+cs); out[k]=(I,f)
    t=T.pivot(index='run',columns='split',values='y').mean().ded; 
    # cosmic tracked fraction ec from ct (share of cosmic among tracks, average pulse)
    fm=(out['ded'][1]*.7+out['par'][1]*.3); ec=ct*t/fm; e12=t*(1-ct)/(1-fm)
    pr=((1-out['ded'][1])*e12+out['ded'][1]*ec)/((1-out['par'][1])*e12+out['par'][1]*ec)-1
    o=s[(s.q=='tracked per own trigger')&(s.arm==a)&(s.split=='ded/par')].iloc[0]
    print(a,'cosmic share of triggers ded %.3f par %.3f, P %.2f %.2f; cosmic tracked fraction %.2f; expected ded/par %+.2f %%, measured %+.2f +- %.2f'%(out['ded'][1],out['par'][1],out['ded'][0],out['par'][0],ec,100*pr,o.diff_pct,o.err_with_scatter))
print(b.I.describe()); x=pd.read_csv('stab_run.csv'); x=x[(x.split=='all')&(x.arm=='sum')]; print(x.pivot(index='run',columns='q',values='y').round(2).head(12)); print(x.pivot(index='run',columns='q',values='e').round(2).head(5))
