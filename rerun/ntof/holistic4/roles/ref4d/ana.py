import pandas as pd,numpy as np
o=pd.concat([pd.read_parquet(f'obs_{i}.parquet') for i in (0,1)],ignore_index=True); o['s']=np.digitize(o.ms,[12,26]); d=o[~o.off]; c=o[o.off&~o.bad1&~o.bad2]
g=d[~d.bad1&~d.bad2]; use=lambda x:~(x.pair.str.contains('D')&(x.s<2)); sig=g[(g.vax<20)&use(g)&(g.open>np.where(g.pair.isin(['AC','BD']),100,30))]; edge=sig[sig.open<=np.where(sig.pair.isin(['AC','BD']),180,140)]
p=edge[edge.prompt]; print('signal pairs',len(p),'events',p.groupby(['file','event_id','tag']).ngroups); print(p.groupby(['pair','s']).size().unstack(fill_value=0)); print('random',(edge.nrand.groupby([edge.pair,edge.s]).sum()*16/450).unstack().round(2))
print('trigger split AC',p[p.pair=='AC'].groupby(['arm1','s']).size().unstack())
L,U=129.1,164.5
def tab(q,nm):
    r={}
    for reg,m in (('sig',q.vax<20),('sb',q.vax.between(30,60)),('mid',q.vax.between(20,30))):
        for w,sl in (('8-12',[0]),('12-26',[1]),('26-76',[2])): z=q[m&q.s.isin(sl)]; r[reg,w]=[((z.open>a)&(z.open<=b)).sum() for a,b in ((100,L),(L,150),(150,U),(U,180))]
    print(nm); print(pd.DataFrame(r,index=['100-129','129-150','150-164.5','>164.5']).T)
a=g[g.pair=='AC']; tab(a[a.prompt],'AC all cuts'); tab(a[a.nrand>0],'random candidates')
b=d[(d.pair=='AC')]; tab(b[(b.late.abs()<8)],'AC no flag, no tok (gated only)'); tab(a[a.late.abs()<8],'flags, no tok'); tab(a,'no wall timing at all'); c=c[c.pair=='AC']; c=c.assign(s=2); tab(c,'cosmic beam off')
for k in ('vax',):
    z=a[a.prompt&(a.open>L)&(a.open<=U)]; print(pd.crosstab(np.where(z.s<2,'early','late'),pd.cut(z.vax,range(0,61,10)))); z=a[a.prompt&(a.open>U)]; print(pd.crosstab(np.where(z.s<2,'early','late'),pd.cut(z.vax,range(0,61,10))))
print(pd.concat([pd.read_csv(f'den_{i}.csv') for i in (0,1)]).groupby(['arm','s']).n.sum().unstack())
