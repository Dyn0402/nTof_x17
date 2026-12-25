import pandas as pd,numpy as np,glob,warnings; warnings.filterwarnings('ignore')
C=pd.read_parquet('late_cand.parquet');C['m']=~C.hit;C['t']/=1e6;C=C[(C.run>84)&(C.run<140)]
print(C.groupby(pd.cut(C.t,np.arange(25,75,3))).m.agg(['size','mean']).round(3).T.to_string())
print(C.groupby(pd.cut(C.fr,[300,500,800,1200,1800,2500,3500,5000,7000,10000,20000,1e9])).m.agg(['size','mean']).round(3).T.to_string())
b=pd.concat([pd.read_parquet(f).assign(run=int(f.split('run_')[1].split('_')[0])) for f in glob.glob('pulses/*.bunches.parquet')]).drop_duplicates(['run','bunch']);C=C.merge(b[['run','bunch','intensity_e10','n_triggers','da_ns','dk','n_core']],on=['run','bunch']);print(C.groupby(C.intensity_e10<600).m.agg(['size','mean']))
g=C.groupby(['run','bunch']).agg(n=('m','size'),k=('m','sum'),i=('intensity_e10','first'),nc=('n_core','first'),nt=('n_triggers','first'),da=('da_ns','first'),dk=('dk','first'));g['f']=g.k/g.n
print(np.histogram(g.f,[0,.001,.05,.1,.2,.3,.5,1.01]))
print(g[g.f>.3].head(12).to_string())
print('time between candidates of the same bunch, missed:',np.percentile(np.diff(C[C.m].sort_values(['run','bunch','t']).t),[5,25,50,75]))
