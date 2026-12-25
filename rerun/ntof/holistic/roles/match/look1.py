from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
b=pd.read_csv('book1.csv'); n=b.select_dtypes('number'); print(n.sum().to_string())
b['f_nob']=b.trig_no_bunch/b.n_stage1; print(b[b.trig_no_bunch>0][['run','subrun','ntof_runs','n_stage1','trig_no_bunch','f_nob','trig_empty_pulse']].sort_values('f_nob',ascending=False).head(45).to_string())
b['f_match']=b.n_match/b.n_phys; print(b.f_match.describe()); print(b.sort_values('f_match')[['run','subrun','n_phys','f_match','n_bunch_unfitted','trig_unfitted']].head(15).to_string())
print(b[(b.n_bunch_unfitted>0)][['run','subrun','n_bunch_unfitted','trig_unfitted']].to_string())
g=pd.read_csv('idgaps.csv'); print(len(g),g.n.sum(),g.n.describe()); print(g.sort_values('n').tail(20)); print(g.groupby(['run']).n.sum())
