"""roompred.py -- captures in the capsule Al per pulse in captrk's bins from the room tally (cumulative, log interpolation) against captrk's capsflux x 1.16 -> roompred.csv"""
import numpy as np,pandas as pd,sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux; from scipy.interpolate import PchipInterpolator as PI
r=pd.read_csv('room_cap.csv'); ed=np.r_[r.lo,r.hi.iloc[-1]]; c=PI(np.log(ed),np.r_[0,r.nw.cumsum()]); o=pd.read_csv('../../holistic4/captrk/capsflux.csv'); n,e=flux.per_pulse(); tt=19.65/np.sqrt(2*np.sqrt(e[1:]*e[:-1])*1.602177e-19/1.674927e-27)*1e3; k0=(o.cap_per_ms*(o.hi-o.lo))[(o.lo>=8)&(o.hi<=12)].sum()/(n*tt)[(tt>8)&(tt<12)].sum()
O=[]
for lo,hi in ((3,5),(5,8),(8,10),(10,12),(12,14),(14,16),(16,20),(20,25)):
    old=sum(k0*(n*tt)[(tt>l)&(tt<l+1)].sum() for l in range(lo,hi)) if hi<=8 else (o.cap_per_ms*(o.hi-o.lo))[(o.lo>=lo)&(o.hi<=hi)].sum(); O.append((lo,hi,old*1.16,float(c(np.log(hi))-c(np.log(lo)))))
O=pd.DataFrame(O,columns='lo hi captrk116 room'.split()); O['room_over']=O.room/O.captrk116
try:
    q=pd.read_csv('capfl.csv'); O['beam']=np.where(q.hi<=8,q.high,q.low); O['room_over_beam']=O.room/O.beam; O['beam_new_old']=q.new_over_old
except Exception as x: print(x)
O.to_csv('roompred.csv',index=False); print(O.round(3).to_string())
