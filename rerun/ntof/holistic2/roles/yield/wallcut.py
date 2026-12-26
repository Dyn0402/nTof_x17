"""wallcut.py [cal] -- leading wall-group spectrum of late triggers with the plastic above 3.3 MeV, data (cosmics subtracted) against the simulation, per arm. Counts per pulse vs wall cut in MeV. -> wallcut.csv"""
import sys; sys.argv=['arms2.py','right']+sys.argv[1:]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("R=pd.DataFrame(R)")[0])
O=[]; print('wall edges MeV',{g:round(float(S.edge('W'+g)/S.W.k[g]),3) for g in S.W.index}); print(S.W.round(3).to_string())
for arm in ARM:
    s=a[a[:,1]==G4[arm]]; rng=np.random.default_rng(7); K=4; kw=np.array([S.W.k[f'{arm}{g}'] for g in(1,2,3,4)]); ec=np.array([float(S.plastic_mV(3.3,f'{arm}{b}')) for b in(1,2)])
    ps=np.concatenate([np.stack([S.smear_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((3,10))],1) for _ in range(K)]); ws=np.concatenate([np.stack([S.smear_wall_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1) for _ in range(K)]); tr=np.tile(s[:,[17,20,23,26]].max(1),K)
    f=lambda p,w:(w/kw).max(1)[(p/ec).max(1)>=1]; g=lambda t:(t[['p1','p2']].to_numpy(),t[['s0','s1','s2','s3']].to_numpy()); d=D[D.arm==ARM.index(arm)]; c=C[C.arm==ARM.index(arm)]; x,y,z=f(ps,ws),f(*g(d)),f(*g(c)); t0=((ps/ec).max(1)>=1).sum()/K/n
    for w in(.25,.3,.35,.4,.45,.5,.6,.7,.8,1.,1.3): r=((y>w).sum()-fo*(z>w).sum())/Q['all']/TF; m=(x>w).sum()/K/n; O.append(dict(arm=arm,w=w,data=r,sim1000=m*1e3,N=r/m,cos=(z>w).sum()))
    print(arm,'plastic>3.3 without wall cut per 1000',round(t0*1e3,2),'median wall of data (cosm. not subtracted)',np.median(y[y>.4]).round(3),'sim',np.median(x[x>.4]).round(3),'cos',np.median(z[z>.4]).round(3))
O=pd.DataFrame(O); O.to_csv('wallcut.csv',index=False)
for v in('data','sim1000','N','cos'): print(v); print(O.pivot(index='w',columns='arm',values=v).round(2).to_string())
