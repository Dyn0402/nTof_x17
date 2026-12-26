import time; from posefit import *
D={a:pd.read_parquet(f'cache/r4_{a}.parquet') for a in 'ACDB'}; dat={a:curve(d.pos.to_numpy(),d.disp.to_numpy(),d.hgt.to_numpy()) for a,d in D.items()}; print({a:v[:,0].round(2).tolist() for a,v in dat.items()})
import pickle; pickle.dump(dat,open('cache/dat.pkl','wb'))
M=Model('ACDB'); t=time.time(); z=M.curve('A',(-15.2,-8.1,-.02,.111,-5.2,-3.6)); print(time.time()-t); print({a:M.curve(a,(-15.2,-8.1,-.02,.111,-5.2,-3.6))[:,0].round(2).tolist() for a in 'ACDB'})
