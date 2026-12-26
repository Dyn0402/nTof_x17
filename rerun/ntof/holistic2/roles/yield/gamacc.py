"""gamacc.py -- counters with capture triggers (4-12 ms), per arm above common energies: data (12B and cosmics subtracted, relative) over the simulated captures at the measured pose (calo's capm). Relative to the mean of the arms. -> gamacc.csv"""
import io,contextlib,sys,glob; sys.argv=['arms2.py','right','tables_new']
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("for arm in ARM:")[0])
C4=pd.read_parquet(B+'escale2/red/cand.parquet',filters=[('t','>',4.),('t','<',12.)]); f12=(np.exp(-4/29.14)-np.exp(-12/29.14))/TF; fc=X['bunches']*8/X['cos_live_ms']
M=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/calo/sim/capm_*.parquet'))]); wt=M.weight.to_numpy(float); print('capture rows',len(M),'weights',np.unique(wt.round(3))[:5]); a2=pd.read_csv('arms2_right_tables_new.csv'); O=[]
for i,arm in enumerate(ARM):
    g=lambda t:(t[['p1','p2']].to_numpy(float),t[['s0','s1','s2','s3']].to_numpy(float)); k=(M.arm==G4[arm]).to_numpy(); s=M[k]; rng=np.random.default_rng(5)
    p=np.stack([S.smear_mV(s[c].to_numpy(float),f'{arm}{j+1}',rng) for j,c in enumerate(('pL','pR'))],1); w=np.stack([S.smear_wall_mV(s[f'g{j}'].to_numpy(float),f'{arm}{j+1}',rng) for j in range(4)],1)
    for ec in('hw',3.3,4.,5.,6.):
        wf=1. if ec=='hw' else 1.15; q=sel(p,w,arm,ec,wf)>=0; m=wt[k][q].sum(); em=np.sqrt((wt[k][q]**2).sum()); y=(sel(*g(C4[C4.arm==i]),arm,ec,wf)>=0).sum(); b12=a2[(a2.bar=='arm')&(a2.arm==arm)&(a2.E.astype(str)==str(ec))&(a2.sel=='all')].rate.iloc[0]*Q['all']*TF*f12; O.append(dict(arm=arm,E=ec,data=(y-b12)/Q['all'],b12share=b12/y,sim=m,r=(y-b12)/m,rel_err=np.hypot(em/m,1/np.sqrt(y))))
O=pd.DataFrame(O); r=O.pivot(index='E',columns='arm',values='r'); r=r.div(r.mean(axis=1),axis=0); e=O.pivot(index='E',columns='arm',values='rel_err'); O.to_csv('gamacc.csv',index=False); print(r.assign(ADBC=(r.A+r.D)/(r.B+r.C),err=e.mean(axis=1)).round(3).to_string()); print(O.pivot(index='E',columns='arm',values='data').round(2).to_string()); print(O.pivot(index='E',columns='arm',values='b12share').round(3).to_string())
