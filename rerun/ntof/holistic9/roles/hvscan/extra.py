from lib import *
import warnings; warnings.filterwarnings('ignore')
# (1) duration: distribution over events of the time between the first and the last strip of the cluster (n>=6), late own triggers; full crossing = upper edge
D=[]; P=[]; N=[]
for f in sorted(glob.glob('meas/*.pkl')):
    R=pd.read_pickle(f); k=os.path.basename(f)[:-4]; run=k.split('__')[0]; dt=R['dt']; late=(dt>25)&(dt<76); 
    for i,a in enumerate(ARMS):
        Vm,Vd=R['set'][a]; hx,hy=(R[a]['x'].n>=3).to_numpy(),(R[a]['y'].n>=3).to_numpy(); h=hx&hy
        P.append(dict(acq=k,run=run,ch=a,Vm=Vm,Vd=Vd,n=late.sum(),kxy=(h&late).sum(),qx=np.median(R[a]['x'].q[h&late]),qy=np.median(R[a]['y'].q[h&late]),scint=R['F'] is not None))
        if R['F'] is None: continue
        on=sel(R['F'],25,76,0,0)==i
        for v in 'xy':
            d=R[a][v]; m=on&h&(d.n>=5).to_numpy(); s=(d.t1-d.t0)[m]; D.append(pd.DataFrame(dict(run=run,ch=a,view=v,Vm=Vm,Vd=Vd,s=s*60)))
D=pd.concat(D); D['g']=np.where(D.run=='run_161','161',np.where(D.run.isin(['run_71','run_75','run_76']),'76','prod')); D.to_parquet('spans.parquet')
rng=np.random.default_rng(3); q=D[D.ch!='B'].groupby(['g','ch','view','Vd','Vm']).s.agg(n='size',med='median',q80=lambda x:x.quantile(.8)).reset_index(); q.to_csv('spans.csv',index=False)
P=pd.DataFrame(P); P.to_csv('pertrigger.csv',index=False)
z=P[P.run.isin(['run_76','run_75','run_71'])&(P.ch!='B')].copy(); g=z.groupby(['ch','Vd','Vm','scint'])[['n','kxy']].sum(); g['p']=g.kxy/g.n; g['e']=np.sqrt(g.p*(1-g.p)/g.n); print(g.p.unstack([1,3]).round(4).to_string())
print(z[z.ch!='D'].groupby(['ch','Vd','Vm','scint'])[['qx','qy']].mean().round(0).to_string())
print(q[q.Vm>=520].pivot_table(index=['g','ch','view','Vm'],columns='Vd',values='q80').round(0).to_string())
