"""trigcache.py -- per run: emulated triggers, shifted triggers (accidentals), bunch charges, time of day -> trg/<run>.npz (skips existing)"""
from lib import *
os.makedirs(D+'trg',exist_ok=True)
for f in sorted(glob.glob(D+'coinc/pairs_*.npz')):
    r=int(f[-10:-4]); o=f'{D}trg/{r}.npz'
    if os.path.exists(o) and os.path.getmtime(o)>os.path.getmtime(f): continue
    try:
        z=load(r); q=dict(zip(z['ix_BunchNumber'],z['ix_PulseIntensity'])); bl=z['bunches']; qa=np.array([q.get(b,0) for b in bl])/7e12; on=(qa>.1).sum()>20
        P,dt,b,q=prep(r,on)
        if len(b)<10: print(r,'few',len(b)); continue
        T=trig(P,dt=dt); S=trig(P,dt=dt,shift=150.); T=T if len(T) else np.zeros(0,[('b','i4'),('t','f8'),('a','i4'),('w','f4'),('p','f4'),('bar','i4'),('g','i4')]); S=S if len(S) else T[:0]
        np.savez(o,T=np.asarray(T),S=np.asarray(S),b=b,q=q,on=on,tmax=P['t_us'].max()/1e3 if len(P) else 0,date=z['ix_Date'][0],time=z['ix_Time'][0],dt=dt,HW=z['HW'],HP=z['HP'],TB=z['TB'],nbh=len(bl),qh=qa.sum())
    except Exception as e: print(r,'ERR',repr(e)[:100])
print(len(glob.glob(D+'trg/*.npz')))
