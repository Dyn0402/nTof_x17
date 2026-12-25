"""Liquid behind late DREAM triggers (slimtrg, >= 40 ms, runs >= 84), on - off window, by plastic energy (12B response)."""
from lib import *; from q2a import f,q
O=[]
for F in sorted(glob.glob('slimtrg/*.parquet')):
    if int(F.split('_')[1])<84: continue
    d=pd.read_parquet(F); d=d[(d.t>=40)&(d.t<76)]; O.append(d)
d=pd.concat(O); a=d.arm.to_numpy(); G=d[['g0','g1','g2','g3']].to_numpy(); x=d[['p1','p2']].to_numpy(); hw=(G.max(1)>=WT[a])&(x>=PT[a][:,None]).any(1); e_=x/K[a]; d['P']=(e_/np.maximum(f[a]-q[a]*e_,.2)).max(1); d=d[hw]; e=[3.3,4.5,5.5,7,9,13.4]; print(len(d),[c for c in d if c.startswith('l')])
rows=[]
for b in range(4):
    z=d[d.arm==b]; o=[]
    for u,v in zip(e[:-1],e[1:]): w=z[(z.P>=u)&(z.P<v)]; o.append((100*(w.l>0).mean(),100*(w.lo>0).mean() if 'lo' in w else np.nan,100/len(w)**.5)); rows.append((ARM[b],u,v,len(w),*o[-1]))
    print(ARM[b],['%.1f (off %.1f) +-%.1f'%t for t in o],'median mV %.1f'%z.l[z.l>0].median())
pd.DataFrame(rows,columns='arm lo hi n on off err'.split()).to_csv('liq2.csv',index=False)
