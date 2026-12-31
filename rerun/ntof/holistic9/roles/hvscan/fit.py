"""fit.py -- summary per (group, chamber, view, Vd, Vm): efficiency relative to the reference setting, gain slopes"""
from lib import *
pd.set_option('display.width',250)
T=pd.read_csv('eff.csv'); T=T[T.ch!='B']; T['grp']=T.run.map(lambda r:'161' if r=='run_161' else 'prod' if r in('run_77','run_79','run_104','run_145','run_162') else '71-76')
def agg(g):
    n=g.non.sum(); e=np.average(g.eff,weights=g.non); s=np.sqrt((g.err**2*g.non**2).sum())/n; sc=np.sqrt(((g.eff-e)**2/g.err**2).sum()/(len(g)-1)) if len(g)>1 else np.nan
    r=dict(k=len(g),non=n,eff=e,err=s,err_sc=s*max(1,sc) if sc==sc else s,acc=np.average(g.acc,weights=g.noff))
    for c in ('q60','q70','a60'): 
        l=np.log(g[c].where(g[c]>0)); r['l'+c]=np.average(l,weights=g.non) if l.notna().all() else np.nan
    r['lq60_sd']=np.log(g.q60.where(g.q60>0)).std(); r['lq60e']=np.sqrt((g.lq60e**2*g.non**2).sum())/n
    for c in ('nstr','nstr_mean','sat','tspan','tp_first','tp_last','nstrip_off','nhit_pre'): r[c]=np.average(g[c],weights=g.non)
    return pd.Series(r)
S=T.groupby(['tag','grp','ch','view','Vd','Vm']).apply(agg,include_groups=False).reset_index(); S.to_csv('summary.csv',index=False)
if __name__=='__main__':
    q=S[(S.grp=='71-76')&(S.tag=='loose')]
    print(q[['ch','view','Vd','Vm','k','non','eff','err_sc','acc','lq60','lq60_sd','nstr','sat','tspan','tp_first','tp_last','nstrip_off','nhit_pre']].round(3).to_string(index=False))
    for g,ranges in (('71-76',((520,560),(520,540))),):
        for ch in 'ACD':
            for v in 'xy':
                for Vd in sorted(q[q.ch==ch].Vd.unique()):
                    for lo,hi in ranges:
                        m=q[(q.ch==ch)&(q['view']==v)&(q.Vd==Vd)&(q.Vm>=lo)&(q.Vm<=hi)&q.lq60.notna()]
                        if len(m)<3: continue
                        w=1/np.hypot(m.lq60e,.07/np.sqrt(m.k)); c,C=np.polyfit(m.Vm-540,m.lq60,1,w=w,cov='unscaled'); print(ch,v,Vd,lo,hi,f'raw slope {10*c[0]:.3f}+-{10*C[0,0]**.5:.3f}')
