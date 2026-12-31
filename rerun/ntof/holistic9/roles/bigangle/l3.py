import pandas as pd,numpy as np; pd.set_option('display.width',220)
o=pd.read_parquet('sing.parquet'); o['off']=(o.st-o.sm)*np.sign(o.st)*o.arm.map(dict(A=245.3,C=233.9,D=251.3))
z=o[(o.arm=='D')&(o.u>90)]; h=z.groupby(pd.cut(z.u,np.arange(90,221,5))); print(pd.DataFrame(dict(n=h.size(),good=h.good.mean(),n_off45=h.apply(lambda q:(q.good&(q.off>45)).sum()),chi=h.chi2dof_x.median(),hq=h.hq.mean(),ntrk=h.n.median(),q=h.q_rel.median(),med=h.sm.median(),hole=h.d_hole.apply(lambda s:s.astype('boolean').mean()))).round(3).to_string())
e=z[(z.u>170)]; print(e.p0_y.describe().round(1).to_dict()); print('runs',e[e.good].run.value_counts().head(8).to_dict()); print('events with >1 track',(e.n>1).mean())
