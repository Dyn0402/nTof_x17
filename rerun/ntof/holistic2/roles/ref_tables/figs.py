"""figs.py -- the figures of this role"""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'legend.frameon':False}); K=dict(A='#2a6fbb',C='#c8553d',D='#3d8f5f',B='#7a5195'); s=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
D=pd.read_parquet('cache/arr.parquet'); D=D[(D.event_id%2==1)&~D.point_like&np.isfinite(D.t_arr_ns)&(D.kind=='other')&(D.nt==1)&(D.nw>=1)&(D.dca_source_mm.abs()<60)&(D.tmax-D.tmin<40)]
f,a=plt.subplots(figsize=(7.2,4.8)); e=[-600,-450,-300,-220,-150,-90,-40,40,90,150,220,300,380,450,600]
for i,c in enumerate('ACD'):
    d=D[D.arm==c]; x=[];y=[];w=[]
    for l,h in zip(e[:-1],e[1:]):
        q=d[(d.tw>=l)&(d.tw<h)]; r=q.t_arr_ns
        if l==-40 or len(q)<12: continue
        x.append(q.tw.median()+(i-1)*7);y.append(r.median());w.append(1.25*s(r)/len(r)**.5)
    a.errorbar(x,y,w,fmt='o',ms=5,color=K[c],label=f'chamber {c}')
a.plot([-600,600],[-600,600],color='.5',lw=1,label='expected: arrival time = wall time'); a.set(xlabel='time of the wall hit of the same arm against the trigger [ns]',ylabel='median of t_arr_ns [ns]',title='Arrival time: right for late tracks, compressed for early ones'); a.legend(); f.tight_layout(); f.savefig('fig_arrival.png',dpi=150)
R=pd.read_csv('bd_ml.csv').set_index('sample'); f,a=plt.subplots(figsize=(7.2,4.8)); V=['8-10','10-14','14-18','18-24','24-40']; X=[9,12,16,21,30]
for n,c,o,l in(('B x > 12 ms v ','.6',-.35,'x view, D from 12 ms'),('B x > 26 ms v ',K['B'],0,'x view, D from 26 ms'),('B y > 26 ms v ',K['C'],.35,'y view, D from 26 ms')): q=R.loc[[n+v for v in V]]; a.errorbar(np.array(X)+o,q.slope,q.e,fmt='o',color=c,label=l)
a.axhspan(.969,.985,color='#2a6fbb',alpha=.2,label='same method on A–C lines'); a.set(xlabel='drift velocity of the pulse, pointing scale [µm/ns]',ylabel='slope of the tangent of B against the B–D line',ylim=(.8,1.1),title='B–D lines: the angle scale of chamber B'); a.legend(ncol=2,loc='upper right',fontsize=9); f.tight_layout(); f.savefig('fig_bd_lines.png',dpi=150)
W=pd.read_csv('b_wall.csv').set_index('sample'); f,(a,b)=plt.subplots(1,2,figsize=(9.6,4.4)); C=['class I','class II','class III','class IV']; a.plot(range(4),W.loc[C].spread,'o',color=K['B'],label='chamber B'); a.axhline(.0678,color=K['A'],label='chamber A'); a.axhline(.0754,color=K['C'],label='chamber C'); a.set(xticks=range(4),xticklabels=['I','II','III','IV'],xlabel='quality class of B',ylabel='spread of tan x about the capsule direction',ylim=(.05,.12),title='Angular spread, clean late tracks'); a.legend()
T=[i for i in W.index if 'after recharge' in i]; x=[np.sqrt(max(float(i.split(', ')[1].split('-')[0]),1)*min(float(i.split('-')[-1].split(' ')[0]),3000)) for i in T]; b.errorbar(x,W.loc[T].slope,W.loc[T].e,fmt='o',color=K['B'],label='slope of the pointing (A 0.958, C 0.959)'); b.errorbar(x,W.loc[T].spread*10,fmt='s',mfc='none',color='.35',label='10 × spread of tan x'); b.axhline(.958,color=K['A'],lw=1); b.set(xscale='log',xlabel='time since the last recharge [s]',ylabel='slope, and 10 × spread',ylim=(.7,1.1),title='Classes I–III after a recharge'); b.legend(); f.tight_layout(); f.savefig('fig_b_quality.png',dpi=150)
D=pd.read_parquet('cache/own.parquet',columns=['arm','ms','run','nt','low_charge','point_like','x_local','q_rel']); D=D[(D.arm=='D')&(D.ms>=26)&(D.nt==1)&~D.low_charge&~D.point_like]; D['l']=np.log(D.q_rel); f,a=plt.subplots(figsize=(7.2,4.8))
for (l,h,n,c) in ((79,132,'runs 79–132',K['A']),(133,162,'runs 133–162',K['C'])): q=D[D.run.between(l,h)]; g=q.groupby((q.x_local//8)).l.agg(['median','std','size']); g=g[g['size']>200]; a.errorbar(g.index*8+4,np.exp(g['median']),1.25*g['std']/g['size']**.5,fmt='o',ms=4,color=c,label=n)
a.axhline(1,color='.5',lw=1); a.set(xlabel='x in chamber D [mm]',ylabel='median of q_rel',ylim=(.5,2),title='Corrected charge of chamber D, late single tracks'); a.legend(); f.tight_layout(); f.savefig('fig_d_gain.png',dpi=150)
