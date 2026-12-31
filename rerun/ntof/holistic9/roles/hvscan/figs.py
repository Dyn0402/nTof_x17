"""figs.py -- four figures; the numbers are in summary.csv, gainA_emulated.csv, gain76_emulated.csv, emu_table.csv, recov.csv, duration.csv"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as p
C=dict(A='#1f77d0',C='#e8743b',D='#1aa179'); S=pd.read_csv('summary.csv'); S=S[S.tag=='loose']; W=pd.read_csv('recov.csv')
f,ax=p.subplots(1,2,figsize=(11,4.2),sharey=True)
for v,m in (('x','o'),('y','s')):
    for Vd,al in ((700,1),(600,.55),(500,.3)):
        q=S[(S.grp=='161')&(S.ch=='A')&(S['view']==v)&(S.Vd==Vd)]; ax[0].errorbar(q.Vm,q.eff,q.err_sc,fmt=m,ms=4,color=C['A'] if v=='x' else 'gray',alpha=al,label=f'A {v}, drift {Vd} V')
for ch in 'ACD':
    for v,m in (('x','o'),('y','s')):
        q=S[(S.grp=='71-76')&(S.ch==ch)&(S['view']==v)&(S.Vd==(550 if ch=='D' else 600))]; ax[1].errorbar(q.Vm,q.eff,q.err_sc,fmt=m+'-',ms=4,color=C[ch],mfc=C[ch] if v=='x' else 'w',label=f'{ch} {v}')
ax[0].set(title='Chamber A, run 161 (9 August)',xlabel='mesh voltage [V]',ylabel='share of own late triggers with a signal',ylim=(0,1)); ax[1].set(title='A, C, D, runs 71-76 (July), lower drift voltage',xlabel='mesh voltage [V]'); [a.legend(fontsize=7,ncol=2) for a in ax]; p.tight_layout(); p.savefig('fig1_efficiency.png',dpi=130); p.close()
f,ax=p.subplots(figsize=(6,4.2)); G=pd.read_csv('gainA_emulated.csv'); g=G[(G.q=='q60')&(G.Vd==700)&(G.Vm>=510)]
for v,m in (('x','o'),('y','s')):
    a=g[g['view']==v]; q=S[(S.grp=='161')&(S.ch=='A')&(S['view']==v)&(S.Vd==700)&(S.Vm>=520)]; ax.errorbar(a.Vm,np.exp(a.lng),a.err*np.exp(a.lng),fmt=m,color=C['A'] if v=='x' else 'gray',label=f'A {v}, corrected (560 V = 1)'); l=q.lq60-q.lq60[q.Vm==560].iloc[0]; ax.plot(q.Vm,np.exp(l),m,mfc='none',color=C['A'] if v=='x' else 'gray',alpha=.5,label=f'A {v}, raw charge')
V=np.arange(505,575); ax.plot(V,2**((V-560)/20),'k--',lw=1,label='factor 2 per 20 V'); ax.set(yscale='log',xlabel='mesh voltage [V]',ylabel='gain relative to 560 V',title='Gas gain of chamber A, run 161'); ax.legend(fontsize=7); p.tight_layout(); p.savefig('fig2_gain.png',dpi=130); p.close()
f,ax=p.subplots(1,2,figsize=(11,4.2),sharey=True)
for a,(r,chs,t) in zip(ax,((['run_161'],'A','Chamber A, run 161'),(['run_71','run_75','run_76'],'ACD','Runs 71-76, large pulses'))):
    for ch in chs:
        for cl in (('ded','par') if ch=='A' and len(chs)==1 else ('ded',)):
            for v,m in (('x','o'),('y','s')): q=W[W.run.isin(r)&(W.ch==ch)&(W['view']==v)&(W.cls==cl)].groupby('Vm').T50.mean(); a.plot(q.index,q,m+('-' if cl=='ded' else ':'),ms=4,color=C[ch],mfc=C[ch] if v=='x' else 'w',label=f'{ch} {v} '+('large' if cl=='ded' else 'small')+' pulses')
    a.set(title=t,xlabel='mesh voltage [V]'); a.legend(fontsize=7)
ax[0].set_ylabel('time until half of the strips work [ms]\n(0 = below 1 ms)'); p.tight_layout(); p.savefig('fig3_recovery.png',dpi=130); p.close()
f,ax=p.subplots(figsize=(6.5,4.2)); d=pd.read_csv('duration.csv'); x=np.arange(len(d)); ax.errorbar(x,d.ratio,d.err,fmt='ko',label='measured'); ax.vlines(x,d.exp_lo,d.exp_hi,color='r',lw=9,alpha=.35,label='Magboltz, water from the drift velocity (A 36.3-40 um/ns)'); ax.plot(x,d.dry,'b_',ms=16,label='Magboltz, dry gas'); ax.set_xticks(x,[f'{a} {l}/{h} V\n{"run 161" if str(r)=="161" else "runs 71-76"}' for a,r,l,h in zip(d.ch,d.run,d.low,d.high)],fontsize=8); ax.set(ylabel='signal duration, low / high drift voltage',ylim=(1,1.4)); ax.legend(fontsize=8); p.tight_layout(); p.savefig('fig4_duration.png',dpi=130)
