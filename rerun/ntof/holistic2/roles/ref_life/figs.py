"""figs.py -- fig_energy_time.png, fig_tau_summary.png, fig_a8.png, fig_pause.png"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from et import *; import pause2 as p2, pause3
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False})
d=prep(ED,(20,79)); b=fitET(d,smooth=(.3,12.,.05)); T=b['T']; tm=(T[1:]+T[:-1])/2; dt=np.diff(T); K=(d['cos']*b['k']+d['acc'])[:,None]+(b['a8']*d['x8']*b['s8'])[:,None]; i0=slice(2,9)
A=np.stack([b['S12'],b['Sc']],1); x=[];e=[]
for j in range(len(tm)):
    y=d['N'][:,j]-(K*dt)[:,j]; v=b['mu'][:,j]; F=(A/v[:,None]).T@A; C=np.linalg.inv(F); x.append(C@(A/v[:,None]).T@y); e.append(np.sqrt(np.diag(C)))
x,e=np.array(x),np.array(e); s12,sc=b['S12'][i0].sum()/d['nb'],b['Sc'][i0].sum()/d['nb']
fig,ax=plt.subplots(figsize=(7.2,4.8)); ax.errorbar(tm,x[:,0]*s12,e[:,0]*s12,fmt='o',ms=3,color='#2a6fbb',label='$^{12}$B spectrum'); ax.errorbar(tm,x[:,1]*sc,e[:,1]*sc,fmt='s',ms=3,color='#c8553d',label='capture spectrum')
ax.plot(tm,s12*expo(T,b['tau']),color='#2a6fbb',lw=1); g=powr(T,4.24,20.); ax.plot(tm,sc*g/g[:5].sum()*b['g'][:5].sum(),color='#c8553d',lw=1); ax.axhline(d['cos'][i0].sum()/d['nb']*b['k'],color='.5',lw=1); ax.text(79,d['cos'][i0].sum()/d['nb']*1.06,'cosmic rays',ha='right',color='.4'); ax.axhline((b['a8']*d['x8']*b['s8'])[i0].sum()/d['nb'],color='#7a5195',lw=1,ls='--'); ax.text(79,(b['a8']*d['x8']*b['s8'])[i0].sum()/d['nb']*.72,'$^{8}$Li',ha='right',color='#7a5195')
ax.set_yscale('log'); ax.set_ylim(2e-3,2.2); ax.set_xlabel('time after the $\\gamma$ flash [ms]'); ax.set_ylabel('triggers of 3.3–7.5 MeV per ms and pulse'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig('fig_energy_time.png',dpi=150)
R=[('role lifetime, time only',29.73,.285),('DREAM tracks, as quoted',29.17,.30),None,('own code, time only, 8Li 11.3±1.6 Hz',29.76,.19),('energy and time, from 2.5 MeV',29.26,.13),('energy and time, from 3.3 MeV',29.52,.17),('energy and time, 8Li free',29.14,.28),('energy and time, nothing assumed on the tail',29.34,.33),('8.5–13 MeV from 20 ms, no tail',30.13,.60),('DREAM tracks, tail free, from 20 ms',29.43,.36),None,('recommended',29.5,.3)]
fig,ax=plt.subplots(figsize=(7.4,4.6)); y=0; yt=[];yl=[]
for r in R:
    y-=1
    if r is None: continue
    ax.errorbar(r[1],y,xerr=r[2],fmt='o',color='#c8553d' if r[0]=='recommended' else '#2a6fbb' if y<-3 else '.45',capsize=2); yt.append(y); yl.append(r[0])
ax.axvline(29.142,color='k',lw=1); ax.text(29.17,-.35,'evaluated 29.14',fontsize=9.5); ax.set_yticks(yt,yl); ax.set_ylim(y-.6,.1); ax.set_xlabel('mean life of $^{12}$B [ms]'); fig.tight_layout(); fig.savefig('fig_tau_summary.png',dpi=150)
R=[('windows without protons',9.07,2.51),('pulse-to-pulse regression',12.02,1.48),('  with 16N and long memory',9.88,2.41),('energy and time fit (12B mean life free)',12.85,3.08),('atoms: largest model, 82 per pulse',4.18,0),('atoms: 82 × 1.9 (12B data / prediction)',7.96,0),('atoms: smallest model, 3.5 per pulse',.18,0)]
fig,ax=plt.subplots(figsize=(7.2,3.9)); [ax.errorbar(v,-i,xerr=s or None,fmt='o' if s else 'D',color='#2a6fbb' if s else '#c8553d',capsize=2) for i,(l,v,s) in enumerate(R)]; ax.axvspan(10,12.6,color='#2a6fbb',alpha=.12,lw=0); ax.axvline(16,color='.5',ls='--',lw=1); ax.set_yticks(-np.arange(len(R)),[r[0] for r in R]); ax.set_xlabel('$^{8}$Li triggers, 3.3–7.5 MeV [Hz per pulse at zero time]'); fig.tight_layout(); fig.savefig('fig_a8.png',dpi=150)
fig,ax=plt.subplots(figsize=(7.2,4.8))
for nm,c in(('29 July','#2a6fbb'),('6 Aug','#c8553d')):
    t,SP,SW=p2.load(nm); a,r,er=p2.bins(t,SW[:,:,:7].sum((1,2)).astype(float),10.); pre=[2.245,9.44] if nm=='6 Aug' else []; p,s,q=pause3.lin(a,r,er,pre+[114.]); ax.errorbar(a,r-p[0],er,fmt='o',ms=3.5,color=c,label=nm); tt=np.linspace(a[0],a[-1],300); ax.plot(tt,sum(pi*2**(-(tt-60)/h) for pi,h in zip(p[1:],pre+[114.])),color=c,lw=1)
ax.set_yscale('log'); ax.set_ylim(1,300); ax.set_xlabel('time after the last recorded pulse [min]'); ax.set_ylabel('wall singles 0.11–1 MeV above the constant [Hz]'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig('fig_pause.png',dpi=150)
