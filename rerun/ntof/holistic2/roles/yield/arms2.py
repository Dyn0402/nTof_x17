"""arms2.py <list: right|drawn> [scale dir] -- 12B decays per nominal pulse each bar and arm needs, 40-74 ms, cosmics subtracted, with scint_cal, at the hardware edges and at common energies (wall group > 1.15 x edge).
Simulation: 6.8e5 posed 12B decays with escale's binary; 'right' = vertex list of the pose, 'drawn' = the list escale used. Even / odd / all runs. -> arms2_<list><tag>.csv"""
import sys,json,glob,numpy as np,pandas as pd
WHICH=sys.argv[1]; CAL=sys.argv[2] if len(sys.argv)>2 else 'tables'; B='/media/dylan/data/x17/holistic2/yield/'; sys.path.insert(0,B+'escale2'); import scint_cal as S
if CAL!='tables': S.P=pd.read_csv(f'{B}escale2/{CAL}/plastic.csv').set_index('bar'); S.W=pd.read_csv(f'{B}escale2/{CAL}/wall.csv').set_index('grp')
ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; TF=np.exp(-40/29.14)-np.exp(-74/29.14); X=json.load(open('expo.json'))
fs=sorted(glob.glob(B+'sim/c[1-4]_n.txt')) if WHICH=='right' else sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic2/escale/sim/b12_[1-4]_n.txt')); a=[];n=0
for f in fs: x=np.fromfile(f.replace('_n.txt','_light.f32'),'f4'); a.append(x[:len(x)//29*29].reshape(-1,29)); n+=int(open(f).read())
a=np.concatenate(a); D=pd.read_parquet('cache40.parquet'); C=pd.read_parquet('cos.parquet'); q={0:0.,1:0.}
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/scint/cand2/*.parquet')): z=pd.read_parquet(f,columns=['run','bunch','ppp']); q[int(z.run.iloc[0])%2]+=z.groupby('bunch').ppp.first().sum()*1e10/7e12
fo=X['bunches']*34/X['cos_live_ms']; Q=dict(even=q[0],odd=q[1],all=q[0]+q[1]); R=[]
def sel(p,w,arm,ec,wf):
    """bar index of the leading bar for passing rows (else -1)"""
    c=np.array([S.edge(f'{arm}{b}') if ec=='hw' else max(float(S.plastic_mV(ec,f'{arm}{b}')),S.edge(f'{arm}{b}')) for b in(1,2)]); we=np.array([S.edge(f'W{arm}{g}') for g in(1,2,3,4)])*wf; r=p/c; return np.where((r.max(1)>=1)&((w/we).max(1)>=1),r.argmax(1),-1)
for arm in ARM:
    s=a[a[:,1]==G4[arm]]; K=4; rng=np.random.default_rng(7); ps=np.concatenate([np.stack([S.smear_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((3,10))],1) for _ in range(K)]); ws=np.concatenate([np.stack([S.smear_wall_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1) for _ in range(K)])
    d=D[D.arm==ARM.index(arm)]; c=C[C.arm==ARM.index(arm)]; g=lambda t:(t[['p1','p2']].to_numpy(),t[['s0','s1','s2','s3']].to_numpy())
    for ec in('hw',3.3,4.,5.,6.):
        wf=1. if ec=='hw' else 1.15; hs=sel(ps,ws,arm,ec,wf); hc=sel(*g(c),arm,ec,wf); hd=sel(*g(d),arm,ec,wf); od=d.run.to_numpy()%2
        for bar in(0,1,'arm'):
            m=(lambda h:h>=0) if bar=='arm' else (lambda h,b=bar:h==b); acc=m(hs).sum()/K/n
            for sm in Q:
                k=m(hd)&((od==0) if sm=='even' else (od==1) if sm=='odd' else True); y=k.sum()-m(hc).sum()*fo*Q[sm]/Q['all']; ey=np.sqrt(k.sum()+m(hc).sum()*(fo*Q[sm]/Q['all'])**2); r=y/Q[sm]/TF; R.append(dict(E=ec,arm=arm,bar='arm' if bar=='arm' else f'{arm}{bar+1}',sel=sm,rate=r,acc1000=1e3*acc,N=r/acc,stat=r/acc*np.hypot(ey/y,1/np.sqrt(acc*n))))
R=pd.DataFrame(R); R.to_csv(f'arms2_{WHICH}_{CAL}.csv',index=False); pd.set_option('display.width',200)
A=R[R.bar=='arm']; print('decays simulated',n,'nominal pulses',{k:round(v) for k,v in Q.items()})
for sm in Q:
    p=A[A.sel==sm].pivot(index='E',columns='arm',values='N').loc[['hw',3.3,4.,5.,6.]]; e=A[A.sel==sm].pivot(index='E',columns='arm',values='stat').loc[p.index]; r=(p.A+p.D)/(p.B+p.C); er=r*np.sqrt((e.A**2+e.D**2)/(p.A+p.D)**2+(e.B**2+e.C**2)/(p.B+p.C)**2); p['mean']=p.mean(axis=1); p['AD/BC']=r; p['err']=er; print(sm); print(p.round(3).to_string())
print(A[A.sel=='all'].pivot(index='E',columns='arm',values='rate').round(2).to_string()); print(A[A.sel=='all'].pivot(index='E',columns='arm',values='acc1000').round(2).to_string())
for sm in('even','odd'): print(sm); print(R[(R.bar!='arm')&(R.sel==sm)].pivot(index='E',columns='bar',values='N').round(0).to_string())
print('stat'); print(R[(R.bar!='arm')&(R.sel=='odd')].pivot(index='E',columns='bar',values='stat').round(0).to_string())
