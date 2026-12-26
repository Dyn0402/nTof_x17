"""figsec.py -- fig_second_tracks_final.png from second_*.csv"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); C='10.9_7'; COL={'A':'#1f6fb4','C':'#c8501e'}
S={p:pd.read_csv(f'second_{p}_sum.csv').set_index(['model','arm']) for p in (C,'10_4.5','12_6','wide')}; D=pd.read_csv(f'second_{C}.csv'); K=pd.read_csv(f'second_{C}_classes.csv'); M=pd.read_csv(f'second_{C}_models.csv').set_index('model'); lam=float(M.par['normal + x times more second electrons born in air'].strip('[]'))
fig,ax=plt.subplots(1,3,figsize=(12.5,4.3),width_ratios=[1,1.15,1.15]); x=ax[0]
for i,a in enumerate(('A','C','C/A')):
    c=COL.get(a,'.25'); r=S[C].loc[('normal',a)]; h=S[C].loc[('heavy',a)]; x.errorbar(i-.12,r.ratio,r.err,fmt='o',color=c,ms=7,capsize=3); x.errorbar(i+.24,h.ratio,h.err,fmt='s',color=c,mfc='w',ms=6,capsize=3)
    for p,mk in (('10_4.5','v'),('12_6','^'),('wide','D')): x.plot(i+.03,S[p].loc[('normal',a)].ratio,mk,color=c,ms=4.5,mfc='w')
for mk,l,f in (('o','normal wrap, offset (10.9, 7.0) mm','.3'),('s','wrap 1.6 × heavier','w'),('v','offset (10, 4.5)','w'),('^','offset (12, 6)','w'),('D','(15.2, 10.2), beam 1.2 × wider','w')): x.plot([],[],mk,color='.3',mfc=f,label=l)
x.axhline(1,color='.5',ls='--',lw=1); x.set_xticks(range(3),['Chamber A','Chamber C','C / A']); x.set_ylim(.8,1.85); x.set_xlim(-.4,2.5); x.set_ylabel('second tracks, data / simulation'); x.legend(frameon=False,fontsize=8.5,loc='upper left')
for x,a in zip(ax[1:],'AC'):
    n=D[(D.arm==a)&(D.model=='normal')]; h=D[(D.arm==a)&(D.model=='heavy')]; e=np.r_[n.lo,n.hi.iloc[-1]]; e[-1]=320; m=(e[1:]+e[:-1])/2; w=np.diff(e)/20
    lo,hi=(n.expected-n.exp_err)/w,(n.expected+n.exp_err)/w; x.fill_between(np.repeat(e,2)[1:-1],np.repeat(lo,2),np.repeat(hi,2),color=COL[a],alpha=.2,lw=0); x.stairs(n.expected/w,e,color=COL[a],lw=1.6,label='$^{12}$B, normal wrap (band: error)'); x.stairs(h.expected/w,e,color='.35',lw=1.2,ls='--',label='$^{12}$B, wrap 1.6 × heavier'); x.stairs((n.expected.values+lam*K[K.arm==a].air.values)/w,e,color='#2a9d5c',lw=1.2,ls=':',label=f'normal, but {1+lam:.1f} × the electrons\nborn in the air (fit)'); x.errorbar(m,n.data/w,n.data_err/w,fmt='o',color='k',ms=4.5,label='data, 25–76 ms')
    x.set(xlabel='distance between the two tracks [mm]',title=f'Chamber {a}',ylim=(0,60),xlim=(0,320)); x.legend(frameon=False,fontsize=8.5,loc='upper right')
ax[1].set_ylabel('second tracks per $10^5$ events\nwith a track, per 20 mm'); fig.tight_layout(); fig.savefig('fig_second_tracks_final.png',dpi=150)
