"""q4.py -- two arms (wall group AND plastic bar above scint's hardware edges in each) in one trigger: match/arms (physical frame, +-25 ns, accidental window at +100 us), runs >= 84, dead-time corrected, per 1e12 p.
Cosmics: the same edges in the beam-off runs 224678-87 (calo/trg). -> q4.csv, q4_ev.parquet"""
import glob,os,numpy as np,pandas as pd
from un1 import lf,E as EE
PT=np.array([[119.1,120.1],[142.3,141.2],[160.4,158.9],[135.4,137.9]]).mean(1); WT=np.array([29.,36.9,39.,40.]); T=[(3,5),(5,8),(8,12),(12,16),(16,25),(25,40),(40,74)]; N=['AB','AC','AD','BC','BD','CD']; IJ=[(i,j) for i in range(4) for j in range(i+1,4)]
# cosmics
n=0; tt=0; K=np.zeros(6); one=0
for f in sorted(glob.glob('../calo/trg/22468[0-7].parquet')+glob.glob('../calo/trg/22467[89].parquet')):
    d=pd.read_parquet(f); d=d[(d.ctl==0)]; b=pd.read_parquet(f[:-8]+'_b.parquet'); tt+=len(b)*(74-1.05)*1e-3; d=d[(d.t>1.05)&(d.t<74)]; w=d[[f'w{i}' for i in range(1,9)]].to_numpy(); g=(w[:,::2]+w[:,1::2]).max(1); a=d.arm.to_numpy().astype(int); ok=(g>=WT[a])&(d[['p1','p2']].max(axis=1).to_numpy()>=PT[a]); d=d[ok].sort_values(['bunch','t']); x=d.bunch.to_numpy()*1e9+d.t.to_numpy()*1e6; g=np.cumsum(np.r_[True,np.diff(x)>100]); m=pd.Series(1<<d.arm.to_numpy().astype(int)).groupby(g).agg(np.bitwise_or.reduce).to_numpy(); one+=len(m); K+=[((m&((1<<i)|(1<<j)))==((1<<i)|(1<<j))).sum() for i,j in IJ]
cos=K/tt; print('beam-off %.0f s, all %.2f Hz, pairs Hz'%(tt,one/tt),dict(zip(N,cos.round(3))))
Y=np.zeros((7,6,2)); V=np.zeros((7,6,2)); A=np.zeros(7); Pp=0; nb=0; EV=[]
for f in sorted(glob.glob('../match/arms/run_*.parquet')):
    r=os.path.basename(f)[:-8]; 
    if int(r.split('_')[1])<84: continue
    bs=pd.concat([pd.read_parquet(x).assign(ntof_run=int(x.split('_')[-2])) for x in glob.glob(f'../match/slimev/{r}_2*_bunches.parquet')]); bs=bs[(bs.has_beam>0)&(bs.intensity_e10>50)&(bs.fitted>0)]; Pp+=bs.intensity_e10.sum()/100; nb+=len(bs)
    d=pd.read_parquet(f).merge(bs[['ntof_run','bunch','intensity_e10']],on=['ntof_run','bunch']); d['t']=d.t_ns/1e6; d=d[(d.t>=3)&(d.t<74)]; j=np.digitize(d.t,EE)-1; w=np.where(d.intensity_e10<600,1/lf['par'][j],1/lf['ded'][j]); k=np.digitize(d.t,[a for a,_ in T])-1; A+=np.bincount(k,w,minlength=7); t=d.trg.to_numpy().astype(int)
    on=np.stack([(d['wmv_'+a]>=WT[i])&(d['pmv_'+a]>=PT[i]) for i,a in enumerate('ABCD')],1); oc=np.stack([(d['c_wmv_'+a]>=WT[i])&(d['c_pmv_'+a]>=PT[i]) for i,a in enumerate('ABCD')],1); me=np.eye(4,dtype=bool)[np.clip(t,0,3)]
    for q,(i,l) in enumerate(IJ):
        s=on[:,i]&on[:,l]; c=((me[:,i]&on[:,i]&oc[:,l])|(me[:,l]&on[:,l]&oc[:,i])); 
        for z,m in enumerate((s,c)): Y[:,q,z]+=np.bincount(k[m],w[m],minlength=7); V[:,q,z]+=np.bincount(k[m],w[m]**2,minlength=7)
    m=on.sum(1)>=2; EV.append(d[m].assign(run=r,mask=(on[m]*[1,2,4,8]).sum(1),wgt=w[m]))
pd.concat(EV).to_parquet('q4_ev.parquet'); O=[]; cs=cos*nb/Pp
for k,(lo,hi) in enumerate(T):
    s=Pp*(hi-lo)*1e-3
    for q in range(6): O.append(dict(lo=lo,hi=hi,pair=N[q],raw=Y[k,q,0]/s,acc=Y[k,q,1]/s,cosmic=cs[q],net=(Y[k,q,0]-Y[k,q,1])/s-cs[q],err=(V[k,q].sum())**.5/s,frac1e5=1e5*((Y[k,q,0]-Y[k,q,1])/s-cs[q])/(A[k]/s),ferr=1e5*V[k,q].sum()**.5/A[k]))
O=pd.DataFrame(O); O.to_csv('q4.csv',index=False); O['s']=(O.net*1e3).map('{:.1f}'.format)+'+-'+(O.err*1e3).map('{:.1f}'.format)+' [acc '+(O.acc*1e3).map('{:.1f}'.format)+']'; print('mean pulse',Pp/nb,'e12; cosmics mHz per 1e12 p',(cs*1e3).round(1)); print(O.pivot(index='pair',columns='lo',values='s').to_string()); print('per 1e5 triggers, net'); print(O.pivot(index='pair',columns='lo',values='frac1e5').round(1).to_string()); print(O.pivot(index='pair',columns='lo',values='ferr').round(1).to_string())
from g4t import load
for s in('b12','lib'):
    d,n_=load(s); d=d.reset_index(drop=True); f=d[(d.w>=.31)&(d.p>=np.array([2.96,2.1,2.28,2.5])[d.arm.to_numpy().astype(int)])]; k=f.groupby('ev').arm.agg(['nunique','sum']); two=f[f.ev.isin(k.index[k['nunique']>=2])].groupby('ev').arm.apply(lambda x:''.join('ABCD'[i] for i in sorted(x))); print(s,'triggered events',len(k),'two-arm',two.value_counts().to_dict())
