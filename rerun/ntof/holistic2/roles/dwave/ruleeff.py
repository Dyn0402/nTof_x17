"""ruleeff.py LIVE_TREE -- effect of the rule against fits on blocked strips: stage3_r5 made from the window run (rule on) against the full run (rule off), same acquisitions.
no_support: fraction of final pointing D tracks with a view with < 2 working channels > 3.5 sigma or none > 5 sigma in the fitted column (peaks of scan_v2)."""
import pandas as pd,numpy as np,glob,os,sys,s1
from wft import io as wio
pm=wio.strip_position_map(s1.cfgof('run_145','stat090_0000')); D={}
fs=[os.path.basename(f) for f in glob.glob('merge/r5_rule/tracks_*.parquet')]; rd=lambda d:pd.concat([pd.read_parquet(f'{d}/{f}') for f in fs],ignore_index=True)
D['rule on']=rd('merge/r5_rule'); tags=set(D['rule on'].tag[D['rule on'].live_src==1]); D['rule off']=rd('merge/r5_full'); D['pass 2']=rd('/media/ucla/work/ntof_pass2/stage3_r4'); print(len(tags),'acquisitions')
G=lambda d,a:d[(d.arm.astype(str)==a)&d.gated.astype(bool)&d.tag.isin(tags)].assign(ms=lambda t:t.t_since_flash_ns/1e6); A=G(D['pass 2'],'A'); A=A[A.dca_source_mm<40]; R=[]; T={}
for n,d in D.items():
    d=G(d,'D').reset_index(drop=True); no=np.full(len(d),np.nan)
    for (r,s,t),q in d.groupby(['run','subrun','tag'],observed=True):
        if not os.path.exists(f'scan_v2/scan_{r}_{s}_{t}_x.npz'): continue
        bad=np.zeros(len(q),bool)
        for p,feu in (('x',1),('y',2)):
            z=np.load(f'scan_v2/scan_{r}_{s}_{t}_{p}.npz'); ix={int(e):i for i,e in enumerate(z['ev'])}; pk,mn=z['pk'],z['mn']
            for j,(e,p0,tn) in enumerate(zip(q.event_id,q[p+'_p0'],q[p+'_tan_theta'])): i=ix[int(e)]; w=(np.abs(pm[feu]-(p0+14*tn))<=14*abs(tn)+2)&(mn[i]>-5); v=pk[i][w]; bad[j]|=not((v>3.5).sum()>=2 and (v>5).any())
        no[q.index]=bad
    d['no_support']=no; T[n]=d
    for lo,hi in ((18,20),(20,22),(22,24),(24,26),(26,30),(30,76)):
        q=d[(d.ms>=lo)&(d.ms<hi)]; p=q[q.dca_source_mm<40]; a=((A.ms>=lo)&(A.ms<hi)).sum(); k=len(p); ns=p.no_support.dropna(); w=(1/p.acc_blocked).sum()/a if 'acc_blocked' in p else np.nan
        R.append(dict(ms=f'{lo}-{hi}',table=n,gated=len(q),no_wall=1-q.wall_D.fillna(False).astype(float).mean(),pointing=k,no_support=ns.mean(),ns_err=np.sqrt(max(ns.mean()*(1-ns.mean()),1/max(len(ns),1))/max(len(ns),1)),DA=k/a,DA_acc=w,err=w*np.sqrt(1/max(k,1)+1/a)))
R=pd.DataFrame(R).sort_values(['ms','table'],kind='stable'); R.to_csv('ruleeff.csv',index=False); print(R.round(3).to_string(index=False))
k=['tag','event_id']; a,b,c=(T[n][(T[n].ms.between(18,24))&(T[n].dca_source_mm<40)] for n in ('rule on','rule off','pass 2')); s=lambda d:set(zip(d.tag,d.event_id)); print('18-24 ms pointing events: rule on',len(s(a)),'off',len(s(b)),'lost by the rule',len(s(b)-s(a)),'won',len(s(a)-s(b)),'gained against pass 2: on',len(s(a)-s(c)),'off',len(s(b)-s(c)))
