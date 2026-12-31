import pandas as pd,numpy as np
D='/media/ucla/work/ntof_pass2/holistic6/ref6a/'; d=pd.read_parquet(D+'dcls.parquet'); pd.set_option('display.width',250)
f=d[d.vax>=150].copy(); f['q']=f.arm1+'>'+f.arm2; f['w1x']=f.pmv2>30
print(f.sort_values(['pair','vax'])[['run','ms','q','vax','Vx','Vy','Vz','open2','doca2','late','t_arr_ns2','t_arr_err_ns2','x_local1','tanx1','x_local2','tanx2','y_local1','y_local2','g1','g2','mv1','mv2','pmv2','q_rel1','q_rel2','trigY']].round(2).to_string(index=False))
