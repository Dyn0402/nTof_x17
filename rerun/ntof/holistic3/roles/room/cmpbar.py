import sys,csv,pandas as pd,numpy as np; from ana import clu
E=[.3,.5,.75,1,1.25,1.5,1.75,2,2.2,2.5,3]
for a in sys.argv[1:]:
    t,n=a.split(':'); n=float(n); e=clu(f'sim/{t}_clu.root'); V=pd.read_csv(f'sim/{t}_vols.csv',keep_default_na=False); e['v']=e.vol.map(dict(zip(V.vol,V.name))).fillna('?'); e=e[(e.v.isin(['BackScintL','BackScintR']))&(e.kind==1)]
    c=sum(int(r['n']) for r in csv.DictReader(open(f'sim/{t}_tally.csv')) if r['kind']=='1' and r['name'] in('BackScintL','BackScintR')); g=np.histogram(e[['p0','p1']].max(axis=1),E)[0]/n
    print(t,'captures in bars per 1e6',round(c/n,1),'spectrum',g.round(1),'sum>.3',g.sum().round(1),'+-',round(g.sum()**.5/n**.5,1))
