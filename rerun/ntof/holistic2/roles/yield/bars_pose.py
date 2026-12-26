"""bars_pose.py -- per bar and per wall group: decays above 3.3 MeV at the poses (all runs, no outside subtraction). A check with data that did not enter the arm fit. -> bars_pose.csv"""
import io,contextlib,sys,glob; sys.argv=['arms2.py','right','tables_new']
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("for arm in ARM:")[0])
O=[]
for nm,fs in dict(q6=['c1','c2','c3','c4'],q8=['q8'],q10=['q10'],q12=['q12']).items():
    try: x=[np.fromfile(B+f'sim/{f}_light.f32','f4') for f in fs]; n=sum(int(open(B+f'sim/{f}_n.txt').read()) for f in fs)
    except FileNotFoundError: continue
    x=np.concatenate([z[:len(z)//29*29].reshape(-1,29) for z in x])
    for i,arm in enumerate(ARM):
        s=x[x[:,1]==G4[arm]]; rng=np.random.default_rng(7); p=np.stack([S.smear_mV(s[:,j],f'{arm}{k+1}',rng) for k,j in enumerate((3,10))],1); w=np.stack([S.smear_wall_mV(s[:,j],f'{arm}{k+1}',rng) for k,j in enumerate((17,20,23,26))],1); g=lambda t:(t[['p1','p2']].to_numpy(),t[['s0','s1','s2','s3']].to_numpy()); d=g(D[D.arm==i]); c=g(C[C.arm==i]); hs,hd,hc=(sel(*u,arm,3.3,1.15) for u in((p,w),d,c))
        for b in(0,1): y=((hd==b).sum()-fo*(hc==b).sum())/Q['all']/TF; m=(hs==b).sum()/n; O.append(dict(cfg=nm,key=f'{arm}{b+1}',N=y/m,stat=y/m/np.sqrt((hs==b).sum())))
        we=np.array([S.edge(f'W{arm}{k}') for k in(1,2,3,4)]); f=lambda u:(u[1]/we).argmax(1)
        for k in range(4): y=(((hd>=0)&(f(d)==k)).sum()-fo*((hc>=0)&(f(c)==k)).sum())/Q['all']/TF; m=((hs>=0)&(f((p,w))==k)).sum(); O.append(dict(cfg=nm,key=f'W{arm}{k+1}',N=y/m*n,stat=y/m*n/np.sqrt(m)))
O=pd.DataFrame(O); O.to_csv('bars_pose.csv',index=False); print(O.pivot(index='key',columns='cfg',values='N').round(0).T.to_string()); p=O[~O.key.str.startswith('W')]; print('bars: mean, rms %',{k:(round(v.N.mean()),round(100*v.N.std()/v.N.mean(),1)) for k,v in p.groupby('cfg')}); print('stat',O.groupby('cfg').stat.mean().round(0).to_dict())
