"""shift.py -- B4C disc and holder moved 4 mm outwards (sh1-3) against slow's pipe_b4c: H captures in the bars and other captures in the set-up, direct / wandered, by first scatter; 478 keV captures in the disc; scatters per neutron. -> shift.csv"""
import pandas as pd,numpy as np,glob,uproot
def load(ts,D,n):
    d=pd.concat([pd.read_csv(f'{D}{t}.scatlog') for t in ts]); s=sum(pd.read_csv(f'{D}{t}.scatlog.scat',names=['v','first','tot','air']).set_index('v')['first'] for t in ts)/n; T=pd.concat([pd.read_csv(f'{D}{t}_tally.csv')[['name','tag']] for t in ts]).drop_duplicates(); return d,s,set(T[T.tag=='setup'].name)
A=load(['pipe_b4c'],'../slow/sim/',1e6); B=load(['sh1','sh2','sh3'],'sim/',1.5e6); R=[]
def an(x,n):
    d,s,S=x; ab=(d.vol=='Slab').sum()/n; d=d[(d.proc=='nCapture')&d.t_us.between(1008,19950)]; dl=d.t_us/1e3-72.2985*19.5/np.sqrt(d.e0)*1e-3; bar=d.vol.str.startswith(('BackScintL','BackScintR'))&(d.Z==1); liq=d.vol.str.startswith('LiqScint')&(d.Z==1); o=dict(absorbed_disc=ab*n)
    for k,m in dict(barH=bar,liqH=liq,setup_other=d.vol.isin(S)&(d.Z>5)&(d.vol!='Slab')).items(): o[k+'_direct']=(m&(dl<=1)).sum(); o[k+'_wand']=(m&(dl>1)).sum(); f=d[m&(dl<=1)]['first'].value_counts(); o.update({f'{k}_{v}':f.get(v,0) for v in('World','pf_window','b4h_plate','Slab','b4h_arm','-')})
    return pd.Series(o),s
a,sa=an(A,1e6); b,sb=an(B,1.5e6); r=pd.DataFrame(dict(old=a,new=b,ratio=b/1.5/a,err=b/1.5/a*np.sqrt(1/a+1/b))); r.to_csv('shift.csv'); print(r.round(3).to_string()); print(pd.DataFrame(dict(old=sa,new=sb)).sort_values('old',ascending=False).head(9).round(4))
