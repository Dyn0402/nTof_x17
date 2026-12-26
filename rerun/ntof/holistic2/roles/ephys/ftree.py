"""ftree.py -- own-arm triggers per 1e12 protons and ms from the full n_TOF pulse trees (calo/trg3; no DREAM dead time), accidentals (ctl) subtracted; compared with DREAM own-arm triggers / live fraction. -> ftree.csv"""
from lib import *
E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]; WT=[29.,37.,40.,40.]; PT=[119.6,141.8,159.6,136.6]; N={}; Q=dict(ded=0.,par=0.); PR={}
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/calo/trg3/*_b.parquet')):
    r=int(f.split('run_')[1].split('_')[0])
    if r<84: continue
    B=pd.read_parquet(f); B=B[(B.has_beam==1)&(B.q>5e11)]; B['cls']=np.where(B.q>=6e12,'ded','par'); d=pd.read_parquet(f[:-10]+'.parquet').merge(B[['bunch','cls']],on='bunch')
    for c in Q: Q[c]+=B.q[B.cls==c].sum()/1e12
    w=d[['g0','g1','g2','g3']].max(1).to_numpy(); p=d[['p1','p2']].max(1).to_numpy(); a=d.arm.to_numpy(); k=(w>=np.array(WT)[a])&(p>=np.array(PT)[a])
    for x in (0,1,2,3):
        for c in Q:
            for z in (0,1): m=k&(a==x)&(d.cls==c).to_numpy()&(d.ctl==z).to_numpy(); N[x,c,z]=N.get((x,c,z),0)+np.histogram(d.t[m],E)[0]
D=den(); R=[]
for x,a in ((0,'A'),(2,'C')):
    for c in Q:
        q=D[(D.arm==a)&(D.cls==c)]; pr=q.drop_duplicates('key').protons.sum(); own=q.groupby('lo').own.sum().to_numpy(); g=[E[i]+(E[i+1]-E[i])*np.linspace(.05,.95,10) for i in range(len(E)-1)]; lf=np.array([1/np.mean(1/live(np.maximum(z,1.05),[c]*10)) for z in g]); dt=np.diff(E)
        n0,n1=N[x,c,0],N[x,c,1]
        for i in range(len(dt)): R.append(dict(arm=a,cls=c,lo=E[i],hi=E[i+1],full=n0[i]/Q[c]/dt[i],acc=n1[i]/Q[c]/dt[i],err=np.sqrt(n0[i])/Q[c]/dt[i],dream=own[i]/lf[i]/pr/dt[i],own=own[i],live=lf[i],prot=pr))
R=pd.DataFrame(R); R['dream/full']=R.dream/R.full; R.to_csv('ftree.csv',index=False); print(Q)
p=R.pivot(index='lo',columns=['arm','cls'],values=['full','err','acc','dream/full']); print(p[:30].round(3).to_string()); 
for a in 'AC': print(a,'full tree ded/par',(p.full[a].ded/p.full[a].par).round(3).tolist(),'dream ded/par',((p.full[a].ded*p['dream/full'][a].ded)/(p.full[a].par*p['dream/full'][a].par)).round(3).tolist())
