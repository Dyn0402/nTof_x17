"""figfin.py -- fig_steps.png (ratio data / simulation, correction by correction, all / even / odd runs), fig_response.png (overlay efficiency against the separation, by run), fig_pose.png (true pair fraction against the place of the 12B)"""
import os; os.environ['CSBASE']='x'; import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/csecond'); from b2ana import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); COL={'A':'#1f6fb4','C':'#c8501e'}
S=pd.read_csv(O+'final_steps.csv'); st=S.step.unique(); lab=['last round','randoms x\noverlay eff.','response of C,\nthree runs','¹²B at the pose\n(10, 4.5) mm','¹²B at the pose\n(10.9, 7.0) mm']; fig,ax=plt.subplots(figsize=(8.5,5))
for a,off in (('A',-.14),('C',.14)):
    for r,mk,dx in (('all','o',0),('even','^',-.07),('odd','v',.07)):
        g=S[(S.arm==a)&(S.runs==r)].set_index('step').loc[st]; x=np.arange(len(st))+off+dx
        if r=='all': ax.errorbar(x,g.ratio,np.hypot(g.err_stat,g.err_common),fmt=mk,color=COL[a],ms=7,capsize=3,label=f'Chamber {a}, all runs')
        else: ax.errorbar(x,g.ratio,g.err_stat,fmt=mk,color=COL[a],mfc='white',ms=4,lw=.8,label=f'{r} runs (stat. error)' if a=='C' else None)
ax.axhline(1,color='.5',ls='--',lw=1); ax.set_xticks(range(len(st)),lab[:len(st)]); ax.set_ylabel('second tracks, data / simulation'); ax.set_ylim(.8,1.75); ax.legend(frameon=False,ncol=2,loc='upper left'); fig.tight_layout(); fig.savefig(O+'fig_steps.png',dpi=150); plt.close()
fig,ax=plt.subplots(1,2,figsize=(9.5,4),sharey=True); x=(B[1:]+B[:-1])/2
for p,a in zip(ax,'AC'):
    F=[('run_145',D+f'bench_{a}_real_s1.parquet',D+f'bench_{a}_real_donors.parquet','r','o')]+[(r,O+f'b2_{a}_{r}.parquet',O+f'b2_{a}_{r}_donors.parquet','r',m) for r,m in (('run_116','s'),('run_156','D'))]+[('digitised',(D+f'bench_{a}_digi_s1.parquet'),D+f'bench_{a}_digi_donors.parquet','d','')]
    if os.path.exists(O+f'b2_{a}_digi.parquet'): F.append(('digi2',O+f'b2_{a}_digi.parquet',O+f'b2_{a}_digi_donors.parquet','d',''))
    dg=[read(a,n,f,d) for n,f,d,k,m in F if k=='d']; e,Z,*_=eff(dg,a,'d',1); p.fill_between(x[1:],e[1:]-Z.std(0)[1:],e[1:]+Z.std(0)[1:],color='.8',label='digitised'); p.plot(x[1:],e[1:],color='.4')
    for i,(n,f,d,k,m) in enumerate(F):
        if k=='r' and os.path.exists(f): e,Z,*_=eff([read(a,n,f,d)],a,'r',1); p.errorbar(x[1:]+3*(i-1),e[1:],Z.std(0)[1:],fmt=m,color=COL[a],alpha=1-.25*i,label=n.replace('_',' '),ms=5)
    p.set_title(f'Chamber {a}'); p.set_xlabel('distance between the two tracks [mm]'); p.legend(frameon=False,loc='lower right'); p.set_ylim(0,1.05)
ax[0].set_ylabel('both tracks found (two real tracks overlaid)'); fig.tight_layout(); fig.savefig(O+'fig_response.png',dpi=150); plt.close()
P=pd.read_csv(O+'side3.csv'); E_=np.array([-1,-.7,-.3,.3,.7,1]); xm=(E_[1:]+E_[:-1])/2; fig,ax=plt.subplots(1,2,figsize=(9,4),sharey=True)
for p,a in zip(ax,'AC'):
    for i,(g,m) in enumerate(zip(P[P.arm==a].itertuples(),'osD')): p.errorbar(xm+.03*(i-1),[getattr(g,f'p{k}') for k in range(5)],[getattr(g,f'e{k}') for k in range(5)],fmt=m,color=COL[a],mfc=['white',COL[a],'.6'][i],ms=5,label=g.sample)
    p.set_title(f'Chamber {a}'); p.set_xlabel('place of the ¹²B on the wrap\n(+1 = side of the chamber, −1 = far side)'); p.set_ylim(0,1.15); p.legend(frameon=False,title='Geant4 sample, beam offset [mm]',loc='lower left')
ax[0].set_ylabel('triggers with a second electron [%]'); fig.tight_layout(); fig.savefig(O+'fig_pose.png',dpi=150)
