"""figcd.py -- fig_residual_pattern.png, fig_ratio_pattern.png, fig_arrival.png from resid_mean.csv, chi2pt.csv, offtime2.csv"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; CA,CC='#1f6fb4','#c8501e'
m=pd.read_csv(O+'resid_mean.csv'); m=m[m.peak_lo==800]; fig,ax=plt.subplots(1,2,figsize=(9,4),sharey=True)
for x,a in zip(ax,'AC'):
    g=m[(m.arm==a)&(m.plane=='y')]; M=g.pivot(index='strip',columns='sample',values='mean'); D=g.pivot(index='strip',columns='sample',values='data'); pk=np.nanmax(D.values); im=x.imshow(100*M.values/pk,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-15,vmax=15,extent=[-.5*60,(M.shape[1]-.5)*60,-8.5,8.5]); x.set_title(f'Chamber {a}, y view'); x.set_xlabel('time in the record [ns]'); x.set_ylim(-5.5,5.5)
ax[0].set_ylabel('strip, counted from the fitted track'); fig.colorbar(im,ax=ax,label='mean of data - model [% of peak]'); fig.savefig(O+'fig_residual_pattern.png',dpi=150,bbox_inches='tight'); plt.close()
c=pd.read_csv(O+'chi2pt.csv'); c=c[c.q=='lnqyqx']; fig,ax=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for x,(along,oth,lab) in zip(ax,(('dx','dy','distance across the strips of x [mm]'),('dy','dx','distance across the strips of y [mm]'))):
    for a,col in (('A',CA),('C',CC)): g=c[(c.arm==a)&(c[oth]==0)].sort_values(along); x.plot(g[along]+.1,g['corr'],'o-',color=col,label=f'Chamber {a}',ms=5)
    x.axhline(0,color='.6',lw=.8); x.set_xlabel(lab); [x.axvline(v,color='.8',lw=.8,ls=':') for v in (.78,1.56)]
ax[0].set_ylabel('correlation of ln(q$_y$/q$_x$)\nof two tracks'); ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(O+'fig_ratio_pattern.png',dpi=150); plt.close()
t=pd.read_csv(O+'offtime2.csv'); t=t[(t.lo>=200)]; fig,x=plt.subplots(figsize=(6,4))
for a,col,eff in (('A',CA,.829),('C',CC,.736)): g=t[t.arm==a]; x.errorbar((g.lo+g.hi)/2+(4 if a=='C' else 0),g.ratio,g.err,xerr=(g.hi-g.lo)/2,fmt='o',color=col,label=f'Chamber {a}'); x.axhline(eff,color=col,ls='--',lw=1)
x.set_xlabel('arrival of the later track after the trigger [ns]'); x.set_ylabel('second tracks, own arm / silent arms'); x.set_ylim(0,3); x.legend(frameon=False); fig.tight_layout(); fig.savefig(O+'fig_arrival.png',dpi=150)
