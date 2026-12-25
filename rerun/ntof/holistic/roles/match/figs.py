"""figs.py -- figures of FINDINGS.txt"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'figure.figsize':(6.6,4.4),'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.grid':True,'grid.color':'#e6e6e6','legend.frameon':False,'savefig.dpi':160}); B,O,G='#2a6fbb','#d9772b','#666'
t=pd.read_csv('match3_t.csv'); u=pd.read_parquet('unm2.parquet',columns=['tb']); nb=int(t.tb.max())+1
import re; s=open('match3.py').read(); m=re.search(r'TB=np\.array\(\[([^\]]*)\]\)|TB=\[([^\]]*)\]',s); print('TB',m and m.group(0)); TB=np.array([float(x) for x in (m.group(1) or m.group(2)).split(',')]); c=(TB[1:]+TB[:-1])/2
f,a=plt.subplots()
for d,col,l in((True,B,'dedicated'),(False,O,'parasitic')):
    q=t[t.ded==d].groupby('tb')[['n','m1','m2']].sum(); 
    for k,mk,ll in(('m1','o','slim match (±25 ns)'),('m2','s','re-timed, wall and plastic within 6 ns')):
        y=q[k]/q.n; a.errorbar(c[q.index.astype(int)],100*y,100*np.sqrt(y*(1-y)/q.n),fmt=mk,color=col,mfc=col if k=='m2' else 'white',ms=5,label=f'{l}, {ll}')
a.set_xlabel('time since flash (ms)'); a.set_ylabel('matched triggers (%)'); a.set_ylim(85,100.5); a.axhline(100,color=G,lw=.8); a.legend(fontsize=8.5,loc='lower right'); f.tight_layout(); f.savefig('fig_match_time.png')
f,a=plt.subplots(); allh=np.array([3996939,4586688,3755811,2585767,1907611,1529449,1277567,1089714,936597,807991,699529,603463,521821,452727,387986]); z=np.array([0,0,0,0,750,26906,51923,41815,35263,30143,26268,23219,20577,18389,16012]); x=np.arange(15)*5+2.5
a.errorbar(x,100*z/allh,100*np.sqrt(z)/allh,fmt='o',color=B); a.axhline(0,color=G,lw=.8); a.set_xlabel('time since flash (ms)'); a.set_ylabel('recorded triggers with no Micromegas hit (%)'); f.tight_layout(); f.savefig('fig_zero_hit.png')
f,ax=plt.subplots(1,2,figsize=(9,4.2))
for a,A in zip(ax,'AC'):
    q=np.load(f'pairs3_{A}.npz'); e=q['E']; x=(e[1:]+e[:-1])/2; a.errorbar(x,q['o'],np.sqrt(q['o']),fmt='o',color='k',ms=4,label='pairs, 25-75 ms'); a.stairs(q['prompt']+q['random'],e,color=B,label='prompt (cosmic pairs) + random'); a.stairs(q['random'],e,color=O,label='random part'); a.set_yscale('log'); a.set_ylim(20,3000); a.set_title(f'chamber {A}',fontsize=10.5); a.set_xlabel('time difference of the two tracks (ns)'); a.set_ylabel('pairs per 40 ns')
ax[0].legend(fontsize=9); f.tight_layout(); f.savefig('fig_pair_dt.png')
f,ax=plt.subplots(1,2,figsize=(9,4.2)); R=pd.read_csv('pairs3.csv'); R=R[R.t_hi-R.t_lo<30]
for a,A in zip(ax,'AC'):
    q=R[R.arm==A]; x=(q.t_lo+q.t_hi)/2
    for k,col in(('prompt',B),('random',O)): a.errorbar(x,q[k+'_pct'],q[f'e_{k}_pct'],xerr=(q.t_hi-q.t_lo)/2,fmt='o',color=col,ms=4,label=k)
    e=29.14*(np.exp(-q.t_lo/29.14)-np.exp(-q.t_hi/29.14))/(q.t_hi-q.t_lo); M=np.c_[e,np.ones(5)]/q.e_random_pct.values[:,None]; p=np.linalg.lstsq(M,q.random_pct/q.e_random_pct,rcond=None)[0]; g=np.linspace(20,75,60); a.plot(g,p[0]*np.exp(-g/29.14)+p[1],color=O,lw=1,label='a exp(-t/29.14 ms) + c'); a.axhline(np.average(q.prompt_pct,weights=1/q.e_prompt_pct**2),color=B,lw=1); a.set_ylim(0,.36); a.set_title(f'chamber {A}',fontsize=10.5); a.set_xlabel('time since flash (ms)'); a.set_ylabel('second tracks per tracked trigger (%)')
ax[0].legend(fontsize=9); f.tight_layout(); f.savefig('fig_pair_rates.png')
D=pd.read_parquet('feat_AC.parquet'); f,ax=plt.subplots(1,2,figsize=(9,4.2)); h=np.arange(-500,501,25)
for a,A in zip(ax,'AC'):
    d=D[(D.arm==A)&D.intime].copy(); z=np.load(f'est_{A}.npz'); F=list(z['F'])
    for p in'XY':
        for k in[k for k in F if k[0]==p]: d[k]=d[k]-d[p+'ftst'].map(d.groupby(p+'ftst')[k].median()).astype(float)
    tc=(d.Xq50+d.Yq50)/2; tb=np.clip(d[F].values-z['med'],-600,600)@z['w']
    for v,col,l in((tc,O,'present time (t0 + u50)'),(tb,B,'column-start time')): a.hist(v-np.median(v),h,histtype='step',color=col,density=True,label=l)
    a.set_title(f'chamber {A}, tracks known to be in time',fontsize=10.5); a.set_xlabel('reconstructed arrival time (ns)'); a.set_ylabel('fraction per ns')
ax[0].legend(fontsize=9); f.tight_layout(); f.savefig('fig_time_estimator.png')
f,a=plt.subplots(); o=pd.read_csv('own.csv').groupby(['run','arm'])[['n','own','n2','nxt']].sum().reset_index(); o['r']=o.run.str[4:].astype(int)
for A,col in(('A',B),('C',O)): q=o[(o.arm==A)&(o.n>200)]; y=q.own/q.n; a.errorbar(q.r,100*y,100*np.sqrt(y*(1-y)/q.n),fmt='o',color=col,ms=4,label=f'{A}: own bunch'); y=q.nxt/q.n2; a.errorbar(q.r,100*y,100*np.sqrt(y*(1-y)/q.n2),fmt='s',mfc='white',color=col,ms=4,label=f'{A}: next bunch, same time')
a.set_ylim(0,104); a.set_xlabel('DREAM run'); a.set_ylabel('tracks with scintillators in the same arm (%)'); a.legend(fontsize=9,loc='center right'); f.tight_layout(); f.savefig('fig_wrong_bunch.png')
q=pd.read_parquet('match3_bunch.parquet'); print(t.groupby('tb')[['n','m1','m2','c2']].sum().pipe(lambda x:x.div(x.n,axis=0)).round(4))
