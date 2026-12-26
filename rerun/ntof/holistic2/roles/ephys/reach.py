"""reach.py -- item 4: 3He captures, internal pairs (M1 55 ub, E0 estimate) and X17 (5.25e-5 of (n,g), the ATOMKI-based number of pairs/q4.py; hypothetical) per time slice and pulse type: made, with DREAM live, reconstructed with the acceptance of pairs/q4.py x working channels; measured background in the same class; gain in sensitivity. -> reach.csv, reach_sum.csv, fig_reach.png"""
from lib import *; import importlib.util as iu, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sp=iu.spec_from_file_location('ylib','/media/ucla/work/ntof_pass2/holistic/yields/lib.py'); Y=iu.module_from_spec(sp); sp.loader.exec_module(Y)
ABS=2.39e6; NP_=5333.; M1=.20136e-6/NP_; E0=.05519e-6/NP_; NG=55e-6/NP_; X17=NG*5.25e-5
Q=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/pairs/q4_acceptance.csv').set_index('source'); A={'same':{k:Q.loc[k,'reco_same_AC'] for k in('M1','E0','X17')},'AC':{k:Q.loc[k,'reco_AC'] for k in('M1','E0','X17')},'ADCD':{k:Q.loc[k,'reco_ADCD'] for k in('M1','E0','X17')}}; YS=dict(M1=M1,E0=E0,X17=X17)
D=den(); D=D[D.arm=='A'].drop_duplicates(['key','cls']); PR=D.groupby('cls').protons.sum()/7.; print('nominal pulses (7e12 p)',PR.to_dict(),'pulses',D.groupby('cls').pulses.sum().to_dict())
LC=pd.read_csv('../eeff/live_corrected.csv'); full=Y.Nn(1e-3,2.); E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]; sh=Y.shape(E,0.)/full*ABS; mid=(E[1:]+E[:-1])/2; R=[]
def lcor(ms,cl):
    q=LC[LC.cls==cl].sort_values('lo'); i=np.clip(np.digitize(ms,q.lo)-1,0,len(q)-1); return q.ratio.to_numpy()[i]*(ms<11)+(ms>=11) if 'ratio' in q else 1.
for cl in ('ded','par'):
    aA=acc(mid,['A']*len(mid),[cl]*len(mid)); aC=acc(mid,['C']*len(mid),[cl]*len(mid)); lf=live(np.maximum(mid,1.06),[cl]*len(mid))*np.array([lcor(m,cl) for m in mid]); 
    for i in range(len(mid)):
        for k,y in YS.items(): R.append(dict(cls=cl,lo=E[i],hi=E[i+1],En_meV_hi=1e3*Y.E_of_t(E[i]),En_meV_lo=1e3*Y.E_of_t(E[i+1]),src=k,absorbed=sh[i]*PR[cl],made=sh[i]*PR[cl]*y,live=lf[i],accA=aA[i],accC=aC[i],recorded=sh[i]*PR[cl]*y*lf[i],same=sh[i]*PR[cl]*y*lf[i]*A['same'][k]*(aA[i]**2*.79**2+aC[i]**2*.66**2)/(.79**2+.66**2),AC=sh[i]*PR[cl]*y*lf[i]*A['AC'][k]*aA[i]*aC[i],ADCD=sh[i]*PR[cl]*y*lf[i]*A['ADCD'][k]*(1 if E[i]>=26 else 0)))
R=pd.DataFrame(R); R.to_csv('reach.csv',index=False); S=[(1.05,3),(3,5),(5,8),(8,12),(12,26),(26,74)]; R['s']=pd.cut(R.lo,[1.05,3,5,8,12,26,74],right=False,labels=False)
g=R.groupby(['src','s','cls'])[['made','recorded','same','AC','ADCD']].sum().unstack('cls'); pd.set_option('display.width',250); print(g.map('{:.2g}'.format).to_string())
ab=R[R.src=='M1'].groupby(['s','cls']).absorbed.sum().unstack(); print('absorptions share per slice\n',(ab.sum(1)/PR.sum()/ABS).round(3).to_dict(),' (n,gamma) captures',(ab.sum(1)*NG).round(1).to_dict())
# measured background: A-C signal region (early2.csv), same-chamber capsule pairs (same.csv)
e2=pd.read_csv('early2.csv'); sm=pd.read_csv('same.csv'); sm=sm[(sm.kind=='capsule pair')&(sm.half=='all')&(sm.cls=='both')]
def bk(lo,ang): z=e2[(e2.pair=='AC')&(e2.angle==ang)&(abs(e2.lo-lo)<.2)].iloc[0]; return z.data,z.expected
O=[]; x=R.groupby(['src','s'])[['recorded','same','AC']].sum()
for i,(lo,hi) in enumerate(S):
    l2={12:12,26:25}.get(lo,lo); same=sm[(abs(sm.lo-l2)<.2)].prompt.sum(); d,b=bk(lo,'all'); dw,bw=bk(lo,'100-160'); O.append(dict(lo=lo,hi=hi,IPC_recorded=x.recorded[('M1',i)]+x.recorded[('E0',i)],IPC_same=x.same[('M1',i)]+x.same[('E0',i)],bg_same=same,IPC_AC=x.AC[('M1',i)]+x.AC[('E0',i)],X17_recorded=x.recorded[('X17',i)],X17_AC=x.AC[('X17',i)],bg_AC=b,data_AC=d,bg_AC_wide=bw,data_AC_wide=dw))
O=pd.DataFrame(O); O.to_csv('reach_sum.csv',index=False); print(O.map(lambda v:f'{v:.3g}').to_string())
for s_,b_ in (('IPC_same','bg_same'),('IPC_AC','bg_AC'),('X17_AC','bg_AC_wide'),('X17_AC','bg_AC')):
    f=O[s_]**2/O[b_].clip(lower=1.); late=f[O.lo>=12].sum(); print(s_,b_,'signal 1-12 / >12: %.2f'%(O[s_][O.lo<12].sum()/O[s_][O.lo>=12].sum()),'by slice',(O[s_]/O[s_][O.lo>=12].sum()).round(2).tolist(),'S/sqrt(B) gain of 8-12 %.2f, 5-12 %.2f, 3-12 %.2f, 1-12 %.2f'%tuple(np.sqrt((late+f[(O.lo>=l)&(O.lo<12)].sum())/late) for l in (8,5,3,1)),'total S %.2g, S/sqrt(B) late %.2g all %.2g'%(O[s_].sum(),late**.5,f.sum()**.5))
fg,ax=plt.subplots(1,2,figsize=(11,4.4)); z=R[R.src=='X17'].groupby('lo')[['made','recorded','AC']].sum(); w=np.diff(E); c=R[R.src=='X17'].groupby(['lo','cls'])[['AC']].sum().unstack()
z=R[R.src=='M1'].groupby(['lo','cls'])[['made','recorded','same']].sum().unstack(); z['hi']=0
for cl,k in (('ded','#c0392b'),('par','#2c7fb8')): ax[0].stairs(z.made[cl]/w,E,color=k,ls=':',label=f'made, {cl}icated' if cl=='ded' else 'made, parasitic'); ax[0].stairs(z.recorded[cl]/w,E,color=k,ls='--',label='recorded (DREAM live)'); ax[0].stairs(z.same[cl]/w/.01,E,color=k,label='and working channels (reconstructed in one chamber x 100)')
ax[0].set(xscale='log',yscale='log',ylim=(1e-5,5),xlabel='time since the γ flash [ms]',ylabel='internal pairs (M1) per ms, all data',xlim=(1,74)); ax[0].legend(frameon=False,fontsize=7.5); m=np.arange(len(O)); lb=[f'{a:g}-{b:g}' for a,b in S]
ax[1].bar(m-.2,O.IPC_AC+O.IPC_same,.38,color='#7fbf7b',label='expected internal pairs, A, C and A-C'); ax[1].bar(m+.2,O.bg_AC+O.bg_same,.38,color='#bbbbbb',label='measured background, same classes'); ax[1].plot(m,O.X17_AC,'D',ms=4,color='#c0392b',label='hypothetical X17, A-C'); ax[1].set(yscale='log',xlabel='time since the γ flash [ms]',ylabel='events in all data',xticks=m,xticklabels=lb,ylim=(1e-6,1e4)); ax[1].legend(frameon=False,fontsize=8); [a.grid(alpha=.25) for a in ax]; fg.tight_layout(); fg.savefig('fig_reach.png',dpi=150)
