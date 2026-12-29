"""inv.py ROOMFILE LOG OUT -- metal mass by distance from the capsule (-12,-35,-6): points in each part's shape, minus parts dropped by Geant4 (SETUP-DUP, GONE in the room log). -> OUT.csv (per part) and shell table"""
import sys,numpy as np,pandas as pd,re
M='/media/ucla/work/ntof_pass2/holistic3/room/'; f,log,out=sys.argv[1:4]; rng=np.random.default_rng(1); C=np.array([-12,-35,-6.])
gone={}
for l in open(M+'logs/'+log):
    w=l.split()
    if w and w[0] in('SETUP-DUP','GONE'): gone[w[1]]=w[0]
def pts(sh,a,n=3000):
    if sh=='box': return rng.uniform(-1,1,(n,3))*a[:3]
    if sh in('tube','cone'):
        if sh=='tube': ri1,ro1,hz=a[:3]; ri2,ro2=ri1,ro1
        else: ri1,ro1,ri2,ro2,hz=a[:5]
        z=rng.uniform(-1,1,n); u=(z+1)/2; ri=ri1+(ri2-ri1)*u; ro=ro1+(ro2-ro1)*u; r=np.sqrt(rng.uniform(ri**2,ro**2)); p=rng.uniform(0,2*np.pi,n); return np.c_[r*np.cos(p),r*np.sin(p),z*hz]
    from matplotlib.path import Path
    hz=a[0]; nh=int(a[1]); i=2; rings=[]
    for h in range(nh+1): k=int(a[i]); i+=1; rings.append(a[i:i+2*k].reshape(-1,2)); i+=2*k
    lo,hi=rings[0].min(0),rings[0].max(0); q=rng.uniform(lo,hi,(60000,2)); ok=Path(rings[0]).contains_points(q)
    for r in rings[1:]: ok&=~Path(r).contains_points(q)
    q=q[ok][:n]; return np.c_[q,rng.uniform(-hz,hz,len(q))]
FE=dict(Fe=.985,steel=.985,SS=.69,elec=.27,Al=.004,concrete=.014); CU=dict(Cu=1.,elec=.10,cable=.44)
S=[0,300,500,700,1000,1500,2000,3000,4000,99999]; R=[]
for l in open(M+'model/'+f):
    c=l.rstrip('\n').split('|'); mat=c[2]; kg=float(c[4])
    if mat in('vacuum',) or c[0] in gone: 
        if c[0] in gone and kg>.05: R.append(dict(id=c[0],tag=c[1],mat=mat,kg=0,kg_left_out=kg,d_min=np.nan,why=gone[c[0]]))
        continue
    a=np.array(c[7].split(),float); X=pts(c[6],a)@np.array(c[8].split(),float).reshape(3,3).T+np.array(c[9].split(),float); d=np.linalg.norm(X-C,axis=1); h=np.histogram(d,S)[0]/len(d)
    R.append(dict(id=c[0],tag=c[1],mat=mat,kg=kg,kg_left_out=0,d_min=d.min(),d_mean=d.mean(),w4pr2=kg*np.mean(1/(4*np.pi*(d/1000)**2)),**{f's{j}':kg*h[j] for j in range(len(h))}))
D=pd.DataFrame(R).fillna(0.); D.to_csv(out+'.csv',index=False); co=[f's{j}' for j in range(len(S)-1)]
T=D.groupby('mat')[co].sum(); T.columns=[f'<{s/1000:g}m' for s in S[1:]]; T.loc['IRON']=sum(T.loc[m]*v for m,v in FE.items() if m in T.index); T.loc['COPPER']=sum(T.loc[m]*v for m,v in CU.items() if m in T.index)
print(T.round(2).to_string()); print('left out',D.groupby('mat').kg_left_out.sum().round(2).to_dict())
T.to_csv(out+'_shells.csv')
