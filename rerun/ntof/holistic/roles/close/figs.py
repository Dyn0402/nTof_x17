"""figs.py -- fig_separation_classes.png, fig_display_sheet.png, chi2 of the separation shape, off-time close pairs after the cut (offtime_after.csv)"""
import sys; sys.path.insert(0,'.'); from cut import *; import disp; import matplotlib.pyplot as plt
Y=pd.read_csv('cut_separation.csv'); fig,ax=plt.subplots(1,3,figsize=(13,4.2),width_ratios=[1,1,.85]); 
for x,a in zip(ax,'AC'):
    o,n=(Y[(Y.arm==a)&(Y['T']==t)].reset_index(drop=True) for t in (9,.85)); W=(n.hi-n.lo)/20; c=(n.hi+n.lo)/2; e=np.r_[n.lo,n.hi.iloc[-1]]; xr=(o.data-n.data)
    x.stairs(n.expected/W,e,color='#2a6fb0',lw=1.6,label='$^{12}$B simulation × response'); x.fill_between(np.repeat(e,2)[1:-1],np.repeat((n.expected-n.expected_err)/W,2),np.repeat((n.expected+n.expected_err)/W,2),color='#2a6fb0',alpha=.2,lw=0); x.stairs(xr/W,e,color='#d99a2b',lw=1.5,ls='--',label='data, X-ray points (taken out)'); x.errorbar(c-1.5,o.data/W,o.data_err/W,fmt='o',mfc='w',color='0.55',ms=4,lw=.9,label='data, all'); x.errorbar(c+1.5,n.data/W,n.data_err/W,fmt='o',color='k',ms=4,label='data without them')
    x.set(title=f'Chamber {a}',xlabel='separation of the two tracks [mm]',ylabel='second tracks per $10^5$ tracked events, per 20 mm',xlim=(0,320),ylim=(0,72)); x.legend(frameon=False,fontsize=8.5)
    for l,q,sig in (('all',o,0),('cut',n,0)):
        k=q.lo>=12; E2=q.data_err**2+q.expected_err**2+(.05*q.random)**2; z=(q.expected*q.data/E2)[k].sum()/(q.expected**2/E2)[k].sum(); print(a,l,'chi2 absolute %.1f / %d; with free normalisation %.2f: %.1f / %d'%(((q.data-q.expected)**2/E2)[k].sum(),k.sum(),z,((q.data-z*q.expected)**2/E2)[k].sum(),k.sum()-1))
x=ax[2]; x.axhline(1,color='0.6',lw=1)
for a,m,d in (('A','o',-2),('C','s',2)):
    for T,f,col in ((9,'w','0.55'),(.85,'k','k')): q=Y[(Y.arm==a)&(Y['T']==T)&(Y.lo>=12)&(Y.lo<220)]; r=q.data/q.expected; x.errorbar((q.lo+q.hi)/2+d,r,r*np.hypot(q.data_err/q.data,q.expected_err/q.expected),fmt=m,color=col if a=='A' else ('#7fb0a0' if T==9 else '#1f7a5c'),mfc='w' if T==9 else None,ms=4.5,lw=.9,label=f'{a}, '+('all' if T==9 else 'X-ray points out'))
x.set(xlabel='separation of the two tracks [mm]',ylabel='data / simulation',ylim=(0,3.6),xlim=(0,230)); x.legend(frameon=False,fontsize=8.5)
for x in ax: x.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig('fig_separation_classes.png',dpi=150)
R_=[]
for a in 'AC':
    b=B[B.arm==a]; k=(abs(b['dt'])>240)&(b.s<80); N=nT(a); R_.append(dict(arm=a,all=k.sum()/N*1e5,after=(k&(b.fm<.85)).sum()/N*1e5,after_err=(k&(b.fm<.85)).sum()**.5/N*1e5,single_f85=(S1[S1.arm==a].f>=.85).mean()*100))
print(pd.DataFrame(R_).round(2)); pd.DataFrame(R_).to_csv('offtime_after.csv',index=False)
PM=disp.posmaps(); sh=[('off',0,'point: X-ray'),('off',5,'point: X-ray'),('off',11,'point: X-ray'),('off',41,'point: X-ray'),('muon',11,'beam-off muon: X-ray'),('muon',17,'beam-off muon: X-ray'),('in',12,'in time: X-ray near mesh'),('in',2,'in time: two electrons'),('in',14,'in time: two electrons'),('in',19,'in time: two electrons'),('off',46,'curling electron'),('in',8,'V shape'),('off',12,'late second track'),('off',42,'late second track'),('digi',2,'digitised: two electrons'),('digi',17,'digitised: V shape')]
f,ax=plt.subplots(4,8,figsize=(16,10.5))
for i,(s,j,l) in enumerate(sh):
    Z=np.load(f'wf_{s}.npz'); r=pd.read_parquet(f'sel_{s}.parquet').iloc[j]
    for k,p in enumerate('xy'): b=ax[i//4,2*(i%4)+k]; disp.draw(b,Z['W'][j][k],Z['noise'][j][k],PM[r.arm][k],r,p); b.set_title(f'{l}\n' if k==0 else f"{r.arm}, Δt {r['dt']:.0f} ns\n",fontsize=9,loc='left'); b.set_xlabel(f'{p} strip position [mm]',fontsize=8); b.set_ylabel('time [ns]' if k==0 else '',fontsize=8)
f.tight_layout(); f.savefig('fig_display_sheet.png',dpi=110)
