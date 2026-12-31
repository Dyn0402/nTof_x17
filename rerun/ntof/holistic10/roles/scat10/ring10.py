"""rings and births outside the capsule, from ring's own model code on: r2 (turned), u2 (as born), f (9e6 complete decays, as born)"""
import sys,os; H=os.getcwd(); R='/media/ucla/work/ntof_pass2/holistic9/ring'; sys.path.insert(0,R); os.chdir(R); from t1 import *; w=data(); w=w[~w.gr].copy(); w['vy']=w.Vy+35; L=lambda f:pd.read_parquet(f).assign(a2l=lambda m:np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0])); M=dict(turned=L('mod_r2.parquet'),born=L('mod_u2.parquet'),complete=L(H+'/mod_f.parquet')); os.chdir(H)
z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b); er=lambda q:(q.groupby('id').w.sum()**2).sum()**.5; O=[]
for a,b in ((0,20),(20,60),(60,150)):
    for l in ('all','A','B','C','D'):
        g=lambda q:q[z(q,a,b)&((q.a2l==l)|(l=='all'))] if 'a2l' in q else q[z(q,a,b)&((q.arm2==l)|(l=='all'))]; o=dict(ring=f'{a}-{b}',arm=l,seen=len(g(w)))
        for n,m in M.items(): o[n]=g(m).w.sum(); o['e_'+n]=er(g(m))
        O.append(o)
O=pd.DataFrame(O); print(O.round(1).to_string()); O.to_csv('ring10.csv',index=False)
f=M['complete']; q=f[f.kind=='b12']; out=np.hypot(q.ox+12.2,q.oz+5.7)>45; 
for nm,k in [(f'ring {a}-{b}',z(q,a,b)) for a,b in ((0,20),(20,60),(60,150))]+[('narrow all',(q.c1.abs()<20)&(q.su.abs()<.45)&(q.sv.abs()<.45)&(q.a2l!='B')),('narrow >.2',(q.c1.abs()<20)&(q.su.abs()<.45)&(q.sv.abs()<.45)&(q.a2l!='B')&(np.maximum((q.tmu-q.su).abs(),(q.tmv-q.sv).abs())>.2))]: print(nm,'births outside the capsule %.1f+-%.1f of %.1f'%(q.w[k&out].sum(),er(q[k&out]),q.w[k].sum()),q[k&out].groupby('ov').w.sum().round(1).to_dict())
for n in ('turned','born','complete'):
    g=O[(O.ring=='60-150')&(O.arm!='all')]; T=g[n].sum(); f_=g.seen.sum()/T; print(n,'ring: common factor %.2f, chi2 over arms %.1f/3'%(f_,((g.seen-f_*g[n])**2/(f_*g[n]+(f_*g['e_'+n])**2)).sum()))
