"""pipecmp.py -- effect of the Kapton window from the corrected runs alone: share s of the captures (1-20 ms) whose neutron first scattered in the exit window; the old window scattered .031/.0128 times more, so new/old = 1/(1 + s (2.42-1)). Direct ratio to runs with the old model where present. -> pipecmp.csv, corr.csv"""
import pandas as pd,numpy as np,os; R=[]; K=.031/.0128; C=[]
def cap(t):
    d=pd.read_csv(f'sim/{t}_tally.csv'); d=d[(d.kind==1)&d.tb.between(25,35)]; b=d.name.str.startswith('BackScint')&(d.Z==1); return d[b].n.sum(),d[(d.tag=='setup')&~b].n.sum()
for t,p,b in(('pipe_none','none','base_none'),('pipe_b4c','B4C','base_b4c'),('pipe_3he','3He','hall0')):
    if not os.path.exists(f'sim/{t}_tally.csv'): continue
    d=pd.read_csv(f'sim/{t}.scatlog'); d=d[(d.proc=='nCapture')&d.t_us.between(1008,19950)]; T=pd.read_csv(f'sim/{t}_tally.csv')[['name','tag']].drop_duplicates(); S=set(T[T.tag=='setup'].name)
    bar=d.vol.str.startswith('BackScint')&(d.Z==1); dl=d.t_us/1e3-72.2985*19.5/np.sqrt(d.e0)*1e-3
    for n,k in(('bar H',bar),('set-up other',d.vol.isin(S)&~bar)):
        for q,m in(('prompt',dl<=1),('wandered',dl>1),('all',dl>-9)):
            z=d[k&m]; s=(z['first']=='pf_window').mean(); f=1/(1+s*(K-1)); r=dict(per=p,what=n,part=q,n=len(z),s_window=s,f=f,ef=np.sqrt(s*(1-s)/len(z))*(K-1)*f*f)
            if q=='all' and os.path.exists(f'sim/{b}_tally.csv') and os.path.getsize(f'sim/{b}_tally.csv')>1e4: x=cap(t)[0 if n=='bar H' else 1]; y=cap(b)[0 if n=='bar H' else 1]; r['direct']=x/y; r['edirect']=x/y*np.sqrt(1/x+1/y)
            R.append(r)
            if q!='all':
                for w in(('soft','step') if n=='bar H' else('hard','e25_3')): C.append(dict(per=p,win=w,part=q,f=f))
R=pd.DataFrame(R); R.to_csv('pipecmp.csv',index=False); print(R.round(3).to_string()); C=pd.DataFrame(C); C.to_csv('corr_new.csv',index=False)
