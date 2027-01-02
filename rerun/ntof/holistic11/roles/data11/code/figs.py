"""figs.py -- fig1 rate against time, fig2 controls, fig3 resonances"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from common import *
O='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic11/roles/data11/'; R=pd.read_csv(O+'data_time.csv'); S=np.load('gains.npz'); C={'none':'#0072B2','B4C':'#E69F00','3He':'#009E73'}; NM={'none':'no target','B4C':'B$_4$C','3He':'$^3$He'}
plt.rcParams.update({'font.size':10.5,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False})
f,a=plt.subplots(figsize=(8,5.3)); 
for tg in RUNS:
    for cl,mk in(('parasitic','o'),('dedicated','s')):
        d=R[(R.target==tg)&(R.pulse_type==cl)]; x=(d.lo_us*d.hi_us)**.5*(.985 if cl=='parasitic' else 1.015); w=np.log10(d.hi_us/d.lo_us)*8; y=d.count_per_7e12/w; e=np.hypot(d['stat'],d['syst'])/w; ok=d.trusted==1
        a.errorbar(x[ok],y[ok],e[ok],fmt=mk,ms=4,color=C[tg],lw=1,label=f'{NM[tg]}, {cl}'); a.errorbar(x[~ok],y[~ok],e[~ok],fmt=mk,ms=4,mfc='w',color=C[tg],lw=.7,alpha=.6)
    d=R[(R.target==tg)&(R.pulse_type=='dedicated')]; a.step(np.r_[d.lo_us,d.hi_us.iloc[-1]],np.r_[d.uncorrected,d.uncorrected.iloc[-1]]/np.r_[np.log10(d.hi_us/d.lo_us)*8,1],where='post',color=C[tg],lw=.8,ls=':')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('time after the flash (µs)'); a.set_ylabel('hard pulses (3–7 MeV), eight bars,\nper 7×10$^{12}$ protons and per 1/8 decade'); a.legend(ncol=3,fontsize=8.5,frameon=False,loc='upper left'); a.set_ylim(1.5,1200); a.set_title('Filled: trusted by the criteria. Open: not trusted. Dotted: dedicated before corrections',fontsize=9.5,loc='left')
b=a.secondary_xaxis('top',functions=(lambda t:(72.2985*19.5/np.maximum(t,1e-9))**2,lambda e:72.2985*19.5/np.maximum(e,1e-12)**.5)); b.set_xlabel('neutron energy at 19.5 m (eV)'); f.tight_layout(); f.savefig(O+'fig1_rate.png',dpi=130)
f,ax=plt.subplots(2,2,figsize=(10,7),sharex=True); ax=ax.ravel()
for tg in RUNS:
    p,d=[R[(R.target==tg)&(R.pulse_type==c)].reset_index() for c in('parasitic','dedicated')]; x=(p.lo_us*p.hi_us)**.5; k=x<8e3
    ax[0].plot(x[k],(d.uncorrected/p.uncorrected)[k],':',color=C[tg]); ax[0].errorbar(x[k],d.ded_over_par[k],d.err_ded_over_par[k],fmt='o',ms=4,color=C[tg],lw=1,label=NM[tg])
    for c,ls in((0,'--'),(1,'-')): ax[1].plot((TB[:-1]*TB[1:])[:20]**.5,S['g_'+tg][c].mean(0)[:20],ls,color=C[tg],label=NM[tg]+(', dedicated' if c else ', parasitic'))
    for q,ls in((p,'--'),(d,'-')): ax[2].plot(x[k],100*q.pileup_share[k],ls,color=C[tg]); ax[2].fill_between(x[k],100*(q.pileup_share-q.pileup_err)[k],100*(q.pileup_share+q.pileup_err)[k],color=C[tg],alpha=.12)
    c3=pd.read_csv(f'c3_{tg}.csv'); ax[3].errorbar((TB[:24]*TB[1:25])**.5,c3.r_fit,c3.e,fmt='o',ms=4,lw=1,color=C[tg])
for a,t in zip(ax,('Dedicated / parasitic (dotted: before corrections)','Energy scale from the 2.2 MeV hydrogen edge (mean of 8 bars)','Pile-up: false hard pulses in % of the true count (solid: dedicated)','Hard counts: n_TOF pulse list / my finder on raw traces')): a.set_title(t,fontsize=9.5,loc='left'); a.set_xscale('log')
ax[0].axhspan(.9,1.1,color='.9',zorder=0); ax[3].axhspan(.93,1.07,color='.9',zorder=0); ax[2].axhline(30,color='.5',lw=.8); ax[0].set_ylim(.7,1.35); ax[3].set_ylim(.8,1.3); ax[0].legend(frameon=False,fontsize=8.5); ax[1].legend(frameon=False,fontsize=7.5,ncol=2); ax[1].set_ylim(.95,1.22)
for a in ax[2:]: a.set_xlabel('time after the flash (µs)')
f.tight_layout(); f.savefig(O+'fig2_controls.png',dpi=120)
import fine as F
def smooth(y,tg):                                                                   # spline, known lines left out of the fit
    u=F.TC_>10
    for e,p in(((5.19,18.05),(579,18.1)) if tg=='none' else [(e,19.65) for e in(35.8,53.7,101.,135.6,177.,239.,318.)]): u&=np.abs(np.log(F.TC_/(72.2985*p/e**.5)))>.045
    F.use=u; return F.fit(y)[1]
f,ax=plt.subplots(3,1,figsize=(9,8),sharex=True); L=lambda e,p:72.2985*p/e**.5
for a,tg in zip(ax,RUNS):
    d=pd.read_csv(f'fine_{tg}.csv'); d['smooth']=smooth(d.n.to_numpy(),tg); d=d[d.lo>11]; n=d.n.to_numpy(); m=d.smooth.to_numpy(); u=len(n)//2*2; n,m=n[:u].reshape(-1,2).sum(1),m[:u].reshape(-1,2).sum(1); t=((d.lo*d.hi)**.5).to_numpy()[:u].reshape(-1,2).mean(1); a.fill_between(t,-100/m**.5,100/m**.5,color='.88',step='mid'); a.step(t,100*(n/m-1),where='mid',color=C[tg],lw=1); a.set_xscale('log'); a.set_ylabel(NM[tg]+'\n% of smooth curve'); y=(-6,10) if tg=='none' else (-15,18) if tg=='B4C' else (-4,18); a.set_ylim(*y)
    for e,nm in((5.19,'Ag'),(18.8,'W'),(132,'Co'),(337,'Mn'),(398,'Cl'),(579,'Cu'),(801,'Bi'),(35.8,'Br')):
        a.axvline(L(e,19.65),color='.4',lw=.7,ls='--'); a.text(L(e,19.65),y[1]*.99,nm,fontsize=8,ha='center',va='top',bbox=dict(fc='w',ec='none',pad=.5))
    if tg=='none':
        for e,nm in((5.19,'Ag at 18.05 m'),(579,'Cu at 18.1 m')): a.axvline(L(e,18.05),color='#D55E00',lw=.9); a.text(L(e,18.05)*.98,y[1]*.72,nm,fontsize=8,ha='right',color='#D55E00')
ax[2].set_xlabel('time after the flash (µs)'); ax[0].set_title('Hard pulses against a smooth curve. Dashed: capture resonances at the set-up (19.65 m). Grey: statistical error',fontsize=9.5,loc='left'); f.tight_layout(); f.savefig(O+'fig3_resonances.png',dpi=120)
