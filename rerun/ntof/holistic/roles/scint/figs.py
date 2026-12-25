"""Final edge table (edges_final.csv) and the figures for FINDINGS.txt."""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from edge2 import sel
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})
E=pd.read_csv('edges.csv'); PR=pd.read_csv('plastic_response.csv').set_index('bar'); ES=pd.read_csv('escale_40_74.csv').set_index('ch'); EC=pd.read_csv('escale_40_74.csv'); M0,M1=[pd.read_csv(f'mix_{k}.csv').set_index('bar').edge_MeV for k in(0,14)]; w=EC[EC.ch.str[0]=='W'].set_index('ch').k_12B
KL=dict(A1=39.7,A2=41.2,B1=75.9,B2=58.4,C1=75.6,C2=63.2,D1=46.1,D2=62.7); MU=dict(A1=38.55,A2=42.87,C1=71.22,C2=68.25,D1=45.64,D2=58.01); OLD=dict(A=(26,112),B=(35,136),C=(38,151),D=(37,130)); F=[]
for r in E.itertuples():
    n=f'{r.arm}{r.ch}'
    if r.kind=='plastic':
        v=[r.T_eq/KL[n],PR.edge_MeV[n]*r.T_eq/PR.edge_mV[n]]+([r.T_eq/MU[n]] if n in MU else []); v=v+[np.nan]*(3-len(v))+[M0[n],M1[n]]; m=(np.nanmin(v)+np.nanmax(v))/2; e=max((np.nanmax(v)-np.nanmin(v))/2,.05*m); F.append((r.kind,n,r.T_eq,r.T_err,r.x10,r.x90,OLD[r.arm][1],m,e,*v))
    else: k=w['W'+n]; T=38.4 if n=='D4' else r.T_eq; F.append((r.kind,n,T,r.T_err,r.x10,r.x90,OLD[r.arm][0],T/k,.05*T/k if n!='D4' else .03,*[np.nan]*5))
F=pd.DataFrame(F,columns='kind ch T_mV err x10 x90 old_mV edge_MeV edge_MeV_err MeV_12B_linear MeV_12B_compressed MeV_muon MeV_12B_compressed_seed2 MeV_12B_plus14pct_plastic_born'.split()); F.to_csv('edges_final.csv',index=False); print(F.round(2).to_string())
C=pd.read_parquet('live_cand.parquet'); L=C[C.t>12]; COL=['#1f4e79','#b5541c','#2e7d4f','#7a4fa3']; e2=E.set_index(['arm','kind','ch'])
fig,ax=plt.subplots(2,4,figsize=(14,6.6),sharey=True)
for a in range(4):
    for row,(kind,chs,bins) in enumerate((('plastic',(1,2),np.arange(.75,1.45,.015)),('wall',(1,2,3,4),np.arange(.6,1.9,.06)))):
        X=ax[row,a]
        for i,c in enumerate(chs):
            d,x0=sel(L[~L.run.between(134,144)],a,kind,c); T=e2.T_eq['ABCD'[a],kind,c]; b=bins*x0*1.03; n=np.histogram(d.x,b)[0]; k=np.histogram(d.x[d.f],b)[0]; q=n>7; p=k/np.maximum(n,1); er=np.sqrt((p*(1-p)+.5/np.maximum(n,1))/np.maximum(n,1)); X.errorbar((b[1:]+b[:-1])[q]/2,p[q],er[q],fmt='o',ms=3,lw=.8,color=COL[i],label=f"{'bar' if kind=='plastic' else 'group'} {c}: {38.4 if kind=='wall' and a==3 and c==4 else T:.0f} mV"); X.axvline(T,color=COL[i],lw=.8,ls='--')
        X.axvline(OLD['ABCD'[a]][row==0],color='0.55',lw=1.6,ls=':',label='edge used so far'); X.set_title(f'{kind} {"ABCD"[a]}',fontsize=11); X.legend(fontsize=8.5,loc='lower right' if row==0 else 'lower right'); X.set_xlabel('amplitude [mV]'); X.set_ylim(-.03,1.05)
for x in ax[:,0]: x.set_ylabel('fraction that triggered DREAM')
fig.tight_layout(); fig.savefig('fig_turnon.png',dpi=130)
fig,ax=plt.subplots(1,3,figsize=(15,4.6)); N={(r.arm,r.kind,r.ch):r.T_eq for r in E.itertuples()}
for X,(fn,lab) in zip(ax,(('edges_time.csv','time since the flash [ms]'),('edges_run.csv','DREAM run'))):
    d=pd.read_csv(fn); d=d[(d.kind=='plastic')&d.T_eq.notna()]
    if 'time' in fn: x=np.array([np.sqrt(np.prod([float(v) for v in s.strip('(]').split(',')])) for s in d.slice]); X.set_xscale('log')
    else: x=d.slice.astype(float).to_numpy()
    for i,(k,g) in enumerate(d.groupby(['arm','ch'])): n=N[k[0],'plastic',k[1]]; sh=(1+.012*(i-3.5)) if 'time' in fn else 1; q=((d.arm==k[0])&(d.ch==k[1])).to_numpy(); X.errorbar(x[q]*sh,g.T_eq/n,g.T_err/n,fmt='o',ms=3.5,lw=.8,color=COL[i//2],mfc=COL[i//2] if i%2==0 else 'w',label=f'{k[0]}{k[1]}')
    X.axhspan(.985,1.015,color='.93',zorder=0); X.axhline(1,color='.5',lw=.8); X.set_ylim(.93,1.07); X.set_xlabel(lab); X.set_title('plastic edge / mean',fontsize=11)
ax[0].legend(ncol=4,fontsize=8.5); d,_=sel(L,3,'wall',4); import teq
for a,g,c in((3,4,COL[3]),(2,3,COL[2]),(1,2,COL[1])):
    d,x0=sel(L,a,'wall',g); T=N['ABCD'[a],'wall',g] if g!=4 else 38.4; v=[(r,teq.teq(q,40,40)) for r,q in d.groupby('run')]; v=[(r,t['T_eq']/T,t['T_err']/T) for r,t in v if 'T_eq' in t]; v=np.array(v,float); ax[2].errorbar(v[:,0],v[:,1],v[:,2],fmt='o',ms=4,lw=.8,color=c,label=f'wall {"ABCD"[a]} group {g}')
ax[2].axhline(1,color='.5',lw=.8); ax[2].set_xlabel('DREAM run'); ax[2].set_title('wall edge / usual value',fontsize=11); ax[2].legend(); fig.tight_layout(); fig.savefig('fig_edge_stability.png',dpi=130)
S=pd.read_csv('sag.csv'); fig,ax=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
for X,k in zip(ax,('plastic','wall')):
    for i,(c,g) in enumerate(S[S.kind==k].groupby('ch')): j=i//2 if k=='plastic' else i; X.errorbar(np.sqrt(g.lo*g.hi)*(1+.015*(i-3)),g.gain_vs_zero_rate,g.gain_err,fmt='o',ms=4,lw=.8,color=COL[j],mfc='w' if k=='plastic' and i%2 else COL[j],label=c)
    X.axhline(1,color='.5',lw=.8); X.set_xscale('log'); X.set_xlabel('time since the flash [ms]'); X.set_title({'plastic':'plastic bars','wall':'SiPM walls'}[k],fontsize=11); X.legend(ncol=4,fontsize=9); X.set_ylim(.83,1.08)
ax[0].set_ylabel('gain in dedicated pulses / gain at zero rate'); fig.tight_layout(); fig.savefig('fig_gain_sag.png',dpi=130)
G=pd.read_csv('ge2.csv'); T=pd.read_csv('ge2trk.csv'); fig,ax=plt.subplots(1,2,figsize=(11,4.3))
for X,q,ti in zip(ax,('ge2','wall24'),('two or more wall groups above 0.285 MeV','wall signal above 2.4 MIP')):
    g=G[G.q==q]; x=np.arange(4); X.errorbar(x-.12,g.data,g.derr,fmt='o',color=COL[0],label='data, all triggers'); X.errorbar(x+.12,g.sim,g.serr,fmt='s',mfc='w',color='#d9822b',label='$^{12}$B simulation, capsule')
    for a,xx in(('A',0),('C',2)):
        for s,m,l in(('track, |dca|<30','^','data, track to the capsule'),('track, |dca|>60','v','data, track > 60 mm away')): v,e=T[(T.arm==a)&(T.sel==s)][q].iloc[0].split(' / ')[0].split('+-'); X.errorbar([xx],[float(v)],[float(e)],fmt=m,color='#2e7d4f' if m=='^' else '#7a4fa3',label=l if a=='A' else None)
    X.set_xticks(x); X.set_xticklabels(list('ABCD')); X.set_xlabel('arm'); X.set_ylabel('% of triggers'); X.set_ylim(0,None); X.set_title(ti,fontsize=11)
ax[0].legend(fontsize=8.5,loc='lower center'); fig.tight_layout(); fig.savefig('fig_second_particle.png',dpi=130)
