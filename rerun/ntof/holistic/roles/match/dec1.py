"""dec1.py run sub -- decoded_root event ids of one tag, against combined hits / stage 1"""
from common import *; import pandas as pd,numpy as np,uproot
run,sub=sys.argv[1:3]; d=f'{EOS}/runs/{run}/{sub}'
for x in ('decoded_root','hits_root','combined_hits_root'):
    l=ls(f'{d}/{x}'); print(x,len(l),[(n,s//1000) for n,s,_ in l[:9]])
s=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/stage1/candidates_{run}_{sub}.parquet',columns=['eventId','tag','bunch','n_hits']); tag=sorted(s.tag.unique())[1]
q=s[s.tag==tag]; u=np.arange(q.eventId.min(),q.eventId.max()+1); miss=np.setdiff1d(u,q.eventId); print(tag,len(q),'missing',len(miss),miss[:10])
l=[n for n,_,_ in ls(f'{d}/decoded_root') if tag in n]
D={}
for n in l:
    f=uproot.open(XF(f'{d}/decoded_root/{n}')); t=f[f.keys()[0]]
    if n==l[0]: print(f.keys(),t.keys(),t.num_entries)
    a=t.arrays(['eventId','timestamp'],library='np') if 'timestamp' in t.keys() else t.arrays(['eventId'],library='np')
    e=a['eventId']; print(n,len(e),len(np.unique(e)),e.min(),e.max(),'missing ids present in decoded:',np.isin(miss,e).sum(),'stage1 not in decoded',(~np.isin(q.eventId,e)).sum())
l=[n for n,_,_ in ls(f'{d}/hits_root') if tag in n]
for n in l:
    f=uproot.open(XF(f'{d}/hits_root/{n}')); t=f[f.keys()[0]]; 
    if n==l[0]: print(f.keys(),t.keys())
    e=np.unique(t['eventId'].array(library='np')); print(n,len(e),'missing present',np.isin(miss,e).sum())
