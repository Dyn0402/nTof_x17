from lib import *
for f in sorted(glob.glob(D+'coinc/pairs_*.npz')):
    r=int(f[-10:-4]); P=load(r)['P']; z=load(r)
    if len(P)==0: continue
    h=np.histogram(P['t_us']/1e3,[0,5,10,15,20,22,24,26,30,40,60,79,81])[0]; print(r,z['ix_Date'][0],z['ix_Time'][0],round(float(P['t_us'].max())/1e3,2),h)
