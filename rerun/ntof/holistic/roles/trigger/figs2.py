"""figs2.py -- fig_trackfraction.png (fraction of own-arm triggers with a track, data against prediction), fig_source.png (what the early trackless triggers are: direction and topology, data against simulated sources) -> pred_trackfraction.csv"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.edgecolor':'#888','axes.grid':True,'grid.color':'#e6e6e6','axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':150,'axes.spines.top':False,'axes.spines.right':False}); col=dict(A='#2a6fbb',B='#8a6bb0',C='#d1652a',D='#4a9a6a')
T=pd.read_csv('q3_time.csv'); O=pd.read_csv('q3_12b.csv').set_index('arm'); S=pd.read_csv('cells.csv'); g=lambda s,c:S[(S.source==s)&(S.arm=='all')][c].iloc[0]
fc,fo=g('capture capsule Al','track'),g('capture other parts','track'); no=g('capture other parts','n'); print('track fractions capsule',fc,'other',fo,'+-',(fo*(1-fo)/no)**.5)
# capsule captures: 26 of (26+243) flux-shaped per pulse (yields 12:34); the 1/v part gains with time as t (t0 normalised so that the integral over 1-20 ms of the measured rest gives the 26)
f,a=plt.subplots(1,2,figsize=(10,3.9),layout='constrained'); P=[]
R=T.groupby('lo').rest_all.sum(); lo=np.unique(T.lo); hi=np.unique(T.hi); tm=(lo+hi)/2; w=hi-lo; m=(lo<20)
x=26/269*tm/((R.to_numpy()*tm*w)[m].sum()/(R.to_numpy()*w)[m].sum())   # share of capsule captures among the non-12B triggers, proportional to t (1/v against flux)
for q in 'AC':
    t=T[T.arm==q]; Y=O.yield_over_acc[q]; pr=((t.b12*O.frac12B[q]).to_numpy()+t.cosmic.to_numpy()*O.cosm_trk_Hz[q]/O.cosm_all_Hz[q]+t.rest_all.clip(lower=0).to_numpy()*Y*(x*fc+(1-x)*fo))/t['all'].to_numpy(); no12=((t.b12*O.frac12B[q]).to_numpy()+t.cosmic.to_numpy()*O.cosm_trk_Hz[q]/O.cosm_all_Hz[q]+t.rest_all.clip(lower=0).to_numpy()*Y*fc)/t['all'].to_numpy(); P.append(pd.DataFrame(dict(arm=q,lo=lo,hi=hi,data=t.frac.to_numpy(),pred=pr,pred_if_all_capsule=no12)))
    a[0].errorbar(tm,t.frac,t.frac_err,fmt='o',ms=3.5,color=col[q],label=f'{q}, data'); a[0].plot(tm,pr,'-',color=col[q],lw=1.3,label=f'{q}, 12B + captures near the station'); a[0].plot(tm,no12,':',color=col[q],lw=1.3,label=f'{q}, if every capture were in the capsule')
a[0].set(xscale='log',xlabel='time since flash [ms]',ylabel='own-arm triggers with a track',ylim=(0,.9)); a[0].legend(fontsize=8.5,loc='upper left')
for q in 'ABCD':
    t=T[T.arm==q]; a[1].errorbar(tm,t.frac,t.frac_err,fmt='o',ms=3.5,color=col[q],label={'B':'B (positions only)','D':'D (loses tracks before 26 ms)'}.get(q,q))
a[1].set(xscale='log',xlabel='time since flash [ms]',ylabel='own-arm triggers with a track',ylim=(0,.9)); a[1].legend(fontsize=9)
for v in a: v.set_xticks([2,5,10,20,50],['2','5','10','20','50'])
f.savefig('fig_trackfraction.png'); plt.close(f); P=pd.concat(P); P.to_csv('pred_trackfraction.csv',index=False); print(P[(P.lo>=5)&(P.lo<30)].round(3).to_string())
D=pd.read_csv('tofdir.csv'); D=D[(D.lo==8)&(D.what=='trackless')]; f,a=plt.subplots(1,3,figsize=(11,3.9),layout='constrained',sharey=True); srcs=[('12B capsule','12B in the capsule'),('gamma axis','7.6 MeV gammas, capsule'),('capture capsule Al','captures in the capsule'),('capture other parts','captures in other parts'),('gamma dump','7.6 MeV gammas, dump')]
ax0=S[(S.source=='capture capsule Al')&(S.arm=='all')]['dt'].iloc[0]; lab=[]; y=0
for s,l in srcs:
    q=S[(S.source==s)&(S.arm=='all')].iloc[0]; n=q.n; e=lambda p:max((p*(1-p)/n)**.5,1.1/n)
    if np.isfinite(q['dt']): a[0].errorbar(q['dt']-ax0,y,xerr=q['dt_e'],fmt='o',color='#777',ms=5)
    a[1].errorbar(100*q.crossed,y,xerr=100*e(q.crossed),fmt='o',color='#777',ms=5); a[2].errorbar(100*q.wall16,y,xerr=100*e(q.wall16),fmt='o',color='#777',ms=5); lab.append(l); y+=1
for q in 'ABCD':
    d=D[D.arm==q].iloc[0]; a[0].errorbar(d.shift_ns,y,xerr=.05,fmt='s',color=col[q],ms=5); r=S[(S.source=='data 8-14 ms rest '+('all' if q=='D' else 'trackless'))&(S.arm==q)].iloc[0]; a[1].plot(100*r.crossed,y,'s',color=col[q],ms=5); a[2].plot(100*r.wall16,y,'s',color=col[q],ms=5); lab.append(f'data {q}, 8-14 ms, '+('all' if q=='D' else 'trackless')); y+=1
a[0].set_yticks(range(y),lab); a[0].invert_yaxis(); a[0].set_xlabel('t(plastic) - t(wall), shift against\noutgoing electrons [ns]'); a[1].set_xlabel('crossed wall group and bar [%]'); a[2].set_xlabel('wall signal > 1.6 MIP [%]'); a[0].axvline(0,color='#bbb',lw=1); f.savefig('fig_source.png')
