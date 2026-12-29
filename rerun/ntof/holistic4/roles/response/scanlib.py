"""scanlib.py -- steps of the two voltage scans, cumulative rates per 7e12 p per step and bar."""
import numpy as np,pandas as pd,datetime as dt
BARS=[a+b for a in 'ABCD' for b in '12']
STEPS={224466:('2026-07-16',[('1500a',1500,'13:04:33','13:32:30'),('1600',1600,'13:32:34','13:42:00'),('1500',1500,'13:42:05','13:51:41'),('1400',1400,'13:51:46','14:01:47'),('1300',1300,'14:01:52','14:11:28'),('1200',1200,'14:11:33','14:21:34'),('1550',1550,'14:21:39','14:31:45'),('1450',1450,'14:31:50','14:40:20'),('1350',1350,'14:40:25','14:49:56'),('1250',1250,'14:50:01','14:59:37'),('nom',None,'15:01:00','15:19:30')]),
 224489:('2026-07-17',[('1600',1600,'17:41:30','17:50:27'),('1500',1500,'17:50:32','18:00:03'),('1400',1400,'18:00:08','18:09:08'),('1300',1300,'18:09:13','18:18:49'),('1200',1200,'18:18:54','18:27:55'),('1550',1550,'18:28:00','18:37:31'),('1450',1450,'18:37:36','18:46:37'),('1350',1350,'18:46:42','18:55:43'),('1250',1250,'18:55:48','19:05:24'),('nom',None,'19:05:45','19:17:30')])}
VN={224466:dict(A1=1325,A2=1275,B1=1325,B2=1300,C1=1300,C2=1300,D1=1300,D2=1300),224489:dict(A1=1303,A2=1242,B1=1376,B2=1279,C1=1180,C2=1307,D1=1303,D2=1417)}
VP=dict(A1=1237,A2=1177,B1=1440,B2=1248,C1=1214,C2=1312,D1=1331,D2=1448)
def load(r):
    z=np.load(f'red_{r}.npz'); day,S=STEPS[r]; ep=lambda s:dt.datetime.strptime(day+' '+s,'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone(dt.timedelta(hours=2))).timestamp(); O={}
    for lab,V,a,b in S:
        i0=int(np.ceil((ep(a)-z['t00'])/30)); i1=int(np.floor((ep(b)-z['t00'])/30)); i0=max(i0,0)
        if i1<=i0: continue
        O[lab]=dict(V=V,Q={x:float(z['Q_'+x][i0:i1].sum()) for x in 'ABCD'},H={x:z['H_'+x][i0:i1].sum(0) for x in BARS})   # H[time,amp]
    return O,z['TE'],z['AE']
def mv_at(h,AE,N):
    """pulse height above which N pulses remain (h = counts per AE bin)"""
    c=np.cumsum(h[::-1])[::-1]; c=np.r_[c,0.]; k=c>0; return np.exp(np.interp(-np.log(N),-np.log(np.maximum(c[1:],1e-9)),np.log(AE[1:])))
