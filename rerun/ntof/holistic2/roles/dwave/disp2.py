"""disp2.py -- choose events of run_145/stat090_0000 tag 002 for the displays (random, seed 0); run after: reco_live on disp_ev.txt"""
import numpy as np,pandas as pd
D=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',filters=[('tag','==','260805_14H06_002'),('gated','==',True)]); G=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trg.parquet',filters=[('tag','==','260805_14H06_002')]); r=np.random.default_rng(0)
junk=D[D.ms.between(8,20)&~D.wall_D].ev.unique(); late=D[(D.ms>30)&D.wall_D].ev.unique(); early=G[(G.is_flash!=1)&G.coinc_D&G.ms.between(19,26)].eventId.unique()
s=np.r_[r.choice(junk,15,False),r.choice(late,8,False),r.choice(early,min(60,len(early)),False)]; print(len(junk),len(late),len(early)); open('disp_ev.txt','w').write('\n'.join(map(str,sorted(set(s)))))
