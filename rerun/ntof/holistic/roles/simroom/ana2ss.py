"""ana2ss.py -- single scattering against option4: true second electron per tracked arm, no trigger (the wall region is cut away at 280 mm, no liquid) -> s2_ss.csv"""
import pandas as pd,glob; O=[]
for k,pre in (('single scattering','test/k_ss_'),('option4','sim/k_base_')):
    v=sorted(glob.glob(pre+'*.parquet')); d=pd.concat([pd.read_parquet(f) for f in v]); n=sum(int(open(f[:-8]+'_n.txt').read()) for f in v); q=d[d.nok>=1]; N=len(q); s=(q.nok>=2).sum(); O.append(dict(physics=k,decays=n,tracked=N,second_pct=100*s/N,err=100*s**.5/N,born_CFRP=(q.s_ov[q.nok>=2]=='He3Cap_CFRP').mean()))
O=pd.DataFrame(O); O.to_csv('s2_ss.csv',index=False); print(O.round(3).to_string())
