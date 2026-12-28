"""accept.py -- triggers per 12B decay: B4C disc samples against the capsule (escale r1-4, offset (10,4.5); yield c1-4, (6,0)), same smearing and edges, bars A1..D1 without D2 -> accept.csv"""
import glob,os,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; L='/media/dylan/data/x17/holistic2/'; F='/media/ucla/work/ntof_pass2/holistic3/fastdata/sim/'
WT=dict(zip(ARM,[29.,37.,40.,40.]))
def light(p):
    fs=sorted(f for q in p.split() for f in glob.glob(q)); x=[];n=0
    for f in fs: z=np.fromfile(f,'f4'); x.append(z[:len(z)//29*29].reshape(-1,29)); n+=int(open(f.replace('_light.f32','_n.txt')).read())
    x=np.concatenate(x); return x[:,1],x[:,[3,10]],x[:,[17,20,23,26]],n
def acc(p,cuts=('hw',3.3,4,5,6,7,7.75),K=6):
    a,P,W,n=light(p); out={}
    for arm in ARM:
        m=a==G4[arm]; r=np.random.default_rng(3); ps=np.concatenate([np.stack([S.plastic_MeV(S.smear_mV(P[m,k],f'{arm}{k+1}',r),f'{arm}{k+1}')[0] for k in(0,1)],1) for _ in range(K)]); ws=np.concatenate([np.stack([S.smear_wall_mV(W[m,k],f'{arm}{k+1}',r) for k in range(4)],1) for _ in range(K)])
        if arm=='D': ps[:,1]=0
        for e in cuts:
            c=np.array([float(S.plastic_MeV(S.edge(f'{arm}{b}'),f'{arm}{b}')[0]) if e=='hw' else e for b in(1,2)]); k=((ps>=c)&(ps>0)).any(1)&(ws>=WT[arm]).any(1); out[arm,e]=(1e3*k.sum()/K/n,1e3*np.sqrt(k.sum()/K)/n)
    return out
if __name__=='__main__':
    T={'capsule (10,4.5)':L+'escale/sim/r[1-4]_light.f32','capsule (6,0)':L+'yield/sim/c[1-4]_light.f32','disc centre fast':F+'c1_light.f32 '+F+'c2_light.f32','disc slow 11B':F+'s1_light.f32','disc on beam':F+'o1_light.f32','disc y+10':F+'yp_light.f32','disc y-40':F+'ym_light.f32'}
    R=[]
    for n,p in T.items():
        if not all(os.path.exists(f.replace('_light.f32','_n.txt')) for q in p.split() for f in (glob.glob(q) or ['x_light.f32'])): print('missing',n); continue
        o=acc(p); R+=[dict(sample=n,arm=a,cut=str(e),p1000=v[0],err=v[1]) for (a,e),v in o.items()]
    R=pd.DataFrame(R); R.to_csv('accept.csv',index=False); g=R.groupby(['cut','sample']).agg(p=('p1000','sum'),e=('err',lambda x:(x**2).sum()**.5)); q=g.p.unstack('sample'); print(q.round(2).to_string()); print((q.div(q['capsule (10,4.5)'],axis=0)).round(3).to_string()); print(R[R.cut=='3.3'].pivot(index='sample',columns='arm',values='p1000').round(2))
