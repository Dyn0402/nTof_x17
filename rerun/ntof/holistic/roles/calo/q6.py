"""Two-arm events: every DREAM trigger (slims, runs >= 84): arm 1 passes the hardware edges, arm 2 has W>=0.285 and P>=2 MeV; sum of the two plastics + two walls (12B response).  Accidentals: arm 2 in the off window.  Cosmics: beam-off trees."""
from lib import *
R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); f=R.f.unstack().to_numpy(); q=R.c.unstack().to_numpy(); PM=2.
def en(d,s=''):
    a=d.arm.to_numpy(); g=d[[f'g{i}{s}' for i in range(4)]].to_numpy()/W[a][:,None]; x=d[['p1'+s,'p2'+s]].to_numpy()/K[a]; x=x/np.maximum(f[a]-q[a]*x,.2); return g.max(1),x.max(1),(g.max(1)*W[a]>=WT[a])&((d[['p1'+s,'p2'+s]].to_numpy()>=PT[a][:,None]).any(1))
tb=[2,4,6,8,12,16,20,25,40,76]; O=[]; N=np.zeros((len(tb)-1,4))
for F in sorted(glob.glob('slimtrg/*.parquet')):
    r=int(F.split('_')[1]); 
    if r<84: continue
    d=pd.read_parquet(F); w,p,h=en(d); wo,po,ho=en(d,'o'); d['h']=h; N+=np.histogram2d(d.t[h],d.arm[h],[tb,np.arange(5)-.5])[0]
    base=dict(e=d.eventId.to_numpy(),arm=d.arm.to_numpy(),t=d.t.to_numpy()); X=pd.DataFrame(dict(base,w=w,p=p,h=h)); Y=pd.DataFrame(dict(base,w=wo,p=po))
    for lab,Z in(('on',X),('off',Y)):
        z=Z[(Z.w>=.285)&(Z.p>=PM)]; m=X[X.h].merge(z[['e','arm','w','p']],on='e',suffixes=('','2')); m=m[m.arm!=m.arm2]; m['k']=lab; m['run']=r; O.append(m)
O=pd.concat(O); O['S']=O.w+O.p+O.w2+O.p2; O.to_parquet('q6_pairs.parquet'); np.save('q6_N.npy',N); print('own triggers per t bin',N.sum(1).astype(int))
O['opp']=(O.arm+O.arm2).isin([2,4])&(O.arm%2==O.arm2%2); O['tb']=pd.cut(O.t,tb)
print(O.groupby(['opp','k','tb'],observed=True).size().unstack().to_string())
