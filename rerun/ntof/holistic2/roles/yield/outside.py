"""outside.py -- 12B born outside the capsule (geant's samples), folded per arm with scint_cal at the hardware edges and at common energies. Triggers per 1e4 decays of an even carbon field (classes weighted with carbon mass) and spectral ratio to the capsule. -> outside.csv"""
import io,contextlib,sys; sys.argv=['arms2.py','right']
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("for arm in ARM:")[0])
T='/media/ucla/work/ntof_pass2/holistic2/geant/tables/'; CL=pd.read_csv(T+'classes.csv').set_index('cls'); O=[]
for cl in ('plastic','liquid','lsvessel','wrap'):
    t=pd.read_parquet(T+f'arms_{cl}.parquet',columns=['arm','pL','pR','g0','g1','g2','g3']); nd=CL.decays[cl]
    u=t[['pL','pR']].max().max(); f=1e-6 if u>1e3 else 1.
    for arm in ARM:
        s=t[t.arm==G4[arm]]; rng=np.random.default_rng(5); p=np.stack([S.smear_mV(s[c].to_numpy()*f,f'{arm}{k+1}',rng) for k,c in enumerate(('pL','pR'))],1); w=np.stack([S.smear_wall_mV(s[f'g{k}'].to_numpy()*f,f'{arm}{k+1}',rng) for k in range(4)],1)
        for ec in('hw',3.3,4.,5.,6.): m=(sel(p,w,arm,ec,1. if ec=='hw' else 1.15)>=0).sum(); O.append(dict(cls=cl,arm=arm,E=ec,per1e4=m/nd*1e4,err=m**.5/nd*1e4,field=m/nd*1e4*CL.carbon_g[cl]/CL.carbon_g.plastic))
O=pd.DataFrame(O); O.to_csv('outside.csv',index=False); print(O.pivot_table(index=['cls','E'],columns='arm',values='per1e4',sort=False).round(2).to_string()); q=O.groupby(['E','arm'],sort=False).field.sum().unstack(); print('even field, plastic decays = 1e4'); print(q.round(1).to_string()); print('(A+D)/(B+C)',((q.A+q.D)/(q.B+q.C)).round(3).to_dict())
R=pd.read_csv('arms2_right_tables.csv'); R=R[(R.bar=='arm')&(R.sel=='all')]; R['E']=R.E.astype(str); a=R.pivot(index='E',columns='arm',values='acc1000'); y=R.pivot(index='E',columns='arm',values='rate'); q.index=q.index.astype(str); q=q.reindex(a.index)
print('relative spectrum outside/capsule, 1 at 3.3 MeV'); x=q/a; print((x/x.loc['3.3']).round(2).to_string())
k=.154*y.loc['hw'].sum()/q.loc['hw'].sum(); print('outside share of 15.4 % of all hardware triggers: share per arm'); z=q*k/y; print(z.round(3).to_string()); c=(y-q*k)/a*1e3; print('capsule decays per pulse after subtraction'); print(c.round(0).assign(ADBC=(c.A+c.D)/(c.B+c.C),mean=c.mean(axis=1)).round(3).to_string()); c.to_csv('capsule_N.csv')
