"""s5_edges.py -- does the 12B second-electron fraction depend on the trigger edges?"""
from s4_src import *; 
F=sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet')); Q=pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in F]); q=prep(Q); q=q[q.ins]; O=[]
for lab,w,p in (('3.2 / 0.285 (used)',.285,3.2),('A 2.95 / 0.315',.315,2.95),('C 2.29 / 0.32',.32,2.29),('A +10%',.35,3.25),('A -10%',.28,2.65),('0.5 MIP',.24,1.67)):
    k=q[(q.wall_bar_eV>=w*1e6)&(q.plas_bar_eV>=p*1e6)]; ok=k.groupby(['ev','arm']).size(); s=q.groupby(['ev','arm']).agg(k=('um','size'),u0=('um','min'),u1=('um','max'),v0=('vm','min'),v1=('vm','max')).loc[ok.index]; n=len(s); two=s[s.k>=2]; h=np.histogram(np.maximum(two.u1-two.u0,two.v1-two.v0),E)[0]; O.append(dict(edges=lab,tracked=n,true=100*len(two)/n,err=100*len(two)**.5/n,both_in_trigger=100*(ok>=2).mean(),foldedA=100*(h*eff['A']).sum()/n/.88,foldedC=100*(h*eff['C']).sum()/n/.88))
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('b12_edges.csv',index=False)
