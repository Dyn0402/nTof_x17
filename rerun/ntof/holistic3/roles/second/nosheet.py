"""nosheet.py -- second tracks without the rear Al sheet: true pairs per tracked own-arm trigger, 25 mm (p12/n12) and drawn (w09/n09), folded with the efficiency by separation; same seeds with / without sheet.
Expected number = old one (ratio.csv) x double ratio, and directly from the new runs. Error of the change from a bootstrap over the primary events (same event = same decay in both). -> nosheet.csv, nosheet_final.csv"""
from lib2 import *; import glob,os,re; sys_=__import__('sys'); sys_.path.insert(0,W2+'holistic2/geant'); import truth2 as T2
SQ=np.array([0,12,24,40,60,80,120,180,1e4]); R=pd.read_csv(S+'ratio_base.csv').set_index(['arm','half']); P=pd.read_parquet(S+'sim_pairs.parquet'); TN=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); w='w_10.9_7'; OLD=pd.read_csv('ratio.csv'); OLD=OLD[OLD.half=='all'].set_index(['build','arm']); BR=pd.read_csv('builds_raw.csv').set_index(['arm','sample']); E={}; N={}
DONE={t:{int(re.search(r'_(\d+)_arms',f).group(1)) for f in glob.glob(S+f'wr/{t}_*_arms.parquet') if os.path.exists(f.replace('_arms.parquet','_skim.csv'))} for t in ('w09','n09','p12','n12')}
rng=np.random.default_rng(5); O=[]; F=[]
for old,new in (('w09','n09'),('p12','n12')):
    I=sorted(DONE[old]&DONE[new]); print(old,new,'jobs',len(I))
    if not I: continue
    for t in (old,new):
        L=[T2.one((i,S+f'wr/{t}_{i}_arms.parquet')) for i in I]; N[t]=sum(x[0] for x in L); E[t]=pd.concat([x[2] for x in L]); E[t]['g']=E[t].job*1000+E[t].event%997
    Y=[]
    for a in 'AC':
        t=TN[TN.arm==G4[a]]; h0=np.histogram(t.s[t.kind=='pair'],SQ,weights=t[w][t.kind=='pair'])[0]/t[w].sum()*1e5; q=P[(P.arm==a)&(P.kind=='pair')]; eff=np.histogram(q.s,SQ,weights=q.w)[0]/h0; r=R.loc[(a,'all')]; o=OLD.loc[(old,a)]; Z={}; B={}
        grp=np.concatenate([[i*1000+k for k in range(997)] for i in I]); wt=rng.poisson(1,(400,len(grp))); wt[0]=1
        for t in (old,new):
            e=E[t][E[t].arm==G4[a]]; p=e[e.kind=='pair']; ef=pd.Series(eff[np.clip(np.digitize(p.s,SQ)-1,0,7)],index=p.index); c=lambda g,v:pd.Series(v).groupby(g.to_numpy()).sum().reindex(grp).fillna(0).to_numpy()
            n=c(e.g,np.ones(len(e))); f=c(p.g,ef.to_numpy()); nr=c(e.g[e.kind=='near'],np.ones((e.kind=='near').sum())); tr=c(p.g[p.s>24],np.ones((p.s>24).sum())); xr=c(e.g[e.xr],np.ones(e.xr.sum())); B[t]=[1e5*(wt@v)/(wt@n) for v in (f,nr,tr,xr)]+[(wt@n)/N[t]]; Z[t]=dict(tracked=len(e),pairs=len(p),born=(1e5*p[p.s>24].groupby('born').size()/len(e)).round(0).to_dict(),ke2=p.ke_2.median(),ke1=p.ke_1.median(),kel=e.ke_1.median())
        rat=[y/x for x,y in zip(B[old],B[new])]; f_=rat[0]; key=pd.merge(E[old][E[old].arm==G4[a]][['job','event']],E[new][E[new].arm==G4[a]][['job','event']]); print(a,'tracked',Z[old]['tracked'],Z[new]['tracked'],'same decay in both',len(key))
        for nme,x in zip(('found pairs','near','true>24','xray','tracked/decay'),rat): print(f'   {nme:14s} old {dict(zip(("found pairs","near","true>24","xray","tracked/decay"),B[old]))[nme][0]:.5g} new {dict(zip(("found pairs","near","true>24","xray","tracked/decay"),B[new]))[nme][0]:.5g} ratio {x[0]:.3f} +- {x[1:].std():.3f}')
        print('   born old',Z[old]['born'],'new',Z[new]['born'])
        # new expectation: pairs old combined x paired ratio; near part scales; xray scales; false stays
        pr=o.pairs*rat[0]; rs=o['rest']*rat[1]; m0=o.pairs+o['rest']+o.xray+o['false']; m=pr[0]+rs[0]+o.xray*rat[3][0]+o['false']; ec=(pr+rs)[1:].std(); e0=o.exp_err*m/m0; em=np.hypot(e0,ec); q_=o.data/m; er=q_*np.hypot(o.data_err/o.data,em/m)
        # direct: new runs alone
        dn=B[new][0][0]; de=B[new][0][1:].std(); md=dn+rs[0]+o.xray*rat[3][0]+o['false']; ed=np.sqrt(max(o.exp_err**2-o.pairs_err**2,0)*(md/m0)**2+de**2); 
        Y.append((q_,er)); F.append(dict(build=new,arm=a,data=o.data,data_err=o.data_err,exp_old=m0,ratio_old=o.ratio,expected=m,exp_err=em,ratio=q_,err=er,excess=o.data-m,excess_err=np.hypot(o.data_err,em),direct=o.data/md,direct_err=o.data/md*np.hypot(o.data_err/o.data,ed/md),pairs_ratio=rat[0][0],pairs_ratio_err=rat[0][1:].std(),near_ratio=rat[1][0],trig_ratio=rat[4][0],trig_ratio_err=rat[4][1:].std(),true24=B[new][2][0],true24_err=B[new][2][1:].std(),tracked_per_decay=B[new][4][0]))
    v=[1/y[1]**2 for y in Y]; c=np.sum([y[0]*z for y,z in zip(Y,v)])/sum(v); F.append(dict(build=new,arm='both',ratio=c,err=np.hypot(sum(v)**-.5,.05)))
o=pd.DataFrame(F); o.to_csv('nosheet_final.csv',index=False); print(o.round(3).T.to_string())
