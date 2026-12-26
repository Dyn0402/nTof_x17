"""poses.py -- decays per pulse and arm for each Geant4 pose sample, scale refitted, outside 12B subtracted (even field, 15.4 % of all hardware triggers). Even and odd runs. -> poses.csv"""
import io,contextlib,sys,glob,os; sys.argv=['arms2.py','right','tables_new']
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("for arm in ARM:")[0])
import json
Y=pd.read_csv('arms2_right_tables_new.csv'); Y['E']=Y.E.astype(str); OUT=pd.read_csv('outside.csv'); OUT['E']=OUT.E.astype(str); q=OUT.groupby(['E','arm']).field.sum(); kk=.154*Y[(Y.bar=='arm')&(Y.sel=='all')&(Y.E=='hw')].rate.sum()/q['hw'].sum(); R=[]
S0=dict(q6=(['c1','c2','c3','c4'],'(6,0)',1.),q6h=(['q6h'],'(6,0)',1.6),q10=(['q10'],'(10,3)',1.),q10h=(['q10h'],'(10,3)',1.6),q12=(['q12'],'(12,6)',1.),q12h=(['q12h'],'(12,6)',1.6)); S0.update(json.load(open('extra_poses.json')) if os.path.exists('extra_poses.json') else {})
for nm,(fs,off,den) in S0.items():
    if not all(os.path.exists(B+f'sim/{f}_n.txt') for f in fs): continue
    x=[]; n=0
    for f in fs: z=np.fromfile(B+f'sim/{f}_light.f32','f4'); x.append(z[:len(z)//29*29].reshape(-1,29)); n+=int(open(B+f'sim/{f}_n.txt').read())
    x=np.concatenate(x)
    for arm in ARM:
        s=x[x[:,1]==G4[arm]]; rng=np.random.default_rng(7); K=4; ps=np.concatenate([np.stack([S.smear_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((3,10))],1) for _ in range(K)]); ws=np.concatenate([np.stack([S.smear_wall_mV(s[:,i],f'{arm}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1) for _ in range(K)])
        for ec in('hw',3.3,4.,5.,6.):
            h=sel(ps,ws,arm,ec,1. if ec=='hw' else 1.15); acc=(h>=0).sum()/K/n
            for sm in('even','odd','all'):
                y=Y[(Y.bar=='arm')&(Y.arm==arm)&(Y.sel==sm)&(Y.E==str(ec))].iloc[0]; ey=y.stat/y.N*y.rate; o=kk*q[(str(ec),arm)]; R.append(dict(cfg=nm,off=off,mass=den,arm=arm,E=str(ec),sel=sm,acc1000=acc*1e3,out=o,N=(y.rate-o)/acc,stat=(y.rate-o)/acc*np.hypot(ey/(y.rate-o),1/np.sqrt(acc*n))))
R=pd.DataFrame(R); R.to_csv('poses.csv',index=False)
for sm in('even','odd'):
    for ec in('hw','3.3','5.0'):
        t=R[(R.sel==sm)&(R.E==ec)]; p=t.pivot(index='cfg',columns='arm',values='N').reindex([c for c in S0 if c in set(t.cfg)]); print(sm,ec); print(p.round(0).assign(mean=p.mean(axis=1).round(0),rms_pct=(100*p.std(axis=1)/p.mean(axis=1)).round(1),ADBC=((p.A+p.D)/(p.B+p.C)).round(3),stat=t.groupby('cfg').stat.mean().round(0)).to_string())
print(R[(R.sel=='all')&(R.E=='3.3')].pivot(index='cfg',columns='arm',values='acc1000').round(2).to_string())
