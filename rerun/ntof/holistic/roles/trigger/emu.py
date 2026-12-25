"""emu.py FILE -- first look: hard-edge emulation against the DREAM triggers of one file: residuals, dead time after a trigger, efficiency, extras."""
import sys,json,glob,os,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic/'; PT=np.array([112.,136.,151.,130.]); WT=np.array([26.,35.,38.,37.])
n=sys.argv[1]; C=pd.read_parquet(f'cand/{n}.parquet'); E=pd.read_parquet(H+f'match/slimev/{n}_events.parquet'); B=pd.read_parquet(f'pulses/{n}.bunches.parquet'); E=E[E.bunch.isin(B.bunch)].sort_values(['bunch','t_pred_ns'])
sub='_'.join(n.split('_')[:4]); off=json.load(open(H+f'match/slimev/{sub}__calibration.json'))['arm_offset_ns']; off=np.array([off[a] for a in 'ABCD'])
a=C.arm.to_numpy(); C['tc']=C.t-off[a]; C['f']=(C.w>=WT[a])&((C.p1>=PT[a])|(C.p2>=PT[a])); key=lambda b,t:b.to_numpy().astype('f8')*1e9+t.to_numpy()
F=C[C.f].copy(); F['k']=key(F.bunch,F.tc); F=F.sort_values('k'); K=F.k.to_numpy(); F=F[np.r_[True,np.diff(K)>100]]; K=F.k.to_numpy()   # OR over arms/groups, 100 ns merge
T=E[E.is_flash==0]; D=key(T.bunch,T.t_pred_ns)
def near(x,y):
    j=np.clip(np.searchsorted(y,x),1,len(y)-1); return np.where(np.abs(y[j]-x)<np.abs(y[j-1]-x),y[j]-x,y[j-1]-x)
r=near(D,K); print('triggers',len(D),'emulated',len(K),'DREAM matched to an emulated one within 40 ns %.4f'%(np.abs(r)<40).mean(),'; shifted by 20 us: %.4f'%(np.abs(near(D+2e4,K))<40).mean(),'slim matched',T.matched.mean())
print('residual percentiles',np.percentile(r[np.abs(r)<60],[2,16,50,84,98]).round(1))
rk=near(K,D); hit=np.abs(rk)<60
allD=np.sort(np.r_[D,key(E[E.is_flash==1].bunch,E[E.is_flash==1].t_pred_ns)]); j=np.searchsorted(allD,K-1000)-1; prev=np.where((j>=0)&(allD[np.maximum(j,0)]//1e9==K//1e9),(K-allD[np.maximum(j,0)])/1e3,np.inf); tm=(K%1e9)/1e6
j2=j-1; prev2=np.where((j2>=0)&(allD[np.maximum(j2,0)]//1e9==K//1e9),(K-allD[np.maximum(j2,0)])/1e3,np.inf)
for lo,hi in ((1,1.5),(1.5,3),(3,6),(6,12),(12,25),(25,74)):
    m=(tm>=lo)&(tm<hi); print(f'{lo}-{hi} ms: emu/bunch/ms {m.sum()/len(B)/(hi-lo):.3f}','eff vs time since last trigger:',[(int(x),round(hit[m&(prev>=x)&(prev<y)].mean(),3),int((m&(prev>=x)&(prev<y)).sum())) for x,y in zip([1,180,200,205,210,215,220,230,250,300,400,600,1000,3000],[180,200,205,210,215,220,230,250,300,400,600,1000,3000,1e9]) if (m&(prev>=x)&(prev<y)).any()])
print('dt between DREAM triggers us, percentiles',np.percentile(np.diff(D)[(np.diff(D)<1e8)&(np.diff(D)>0)]/1e3,[0,.1,1,5,25]).round(2)); print('first trigger ms',np.percentile(T.groupby('bunch').t_pred_ns.min()/1e6,[1,50,99]).round(4),'last',np.percentile(T.groupby('bunch').t_pred_ns.max()/1e6,[1,50,99,100]).round(3))
