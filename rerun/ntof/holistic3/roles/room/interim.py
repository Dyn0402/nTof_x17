"""interim.py -- room model against the data per decade and per time window (tcomp.csv of early). Writes interim_time.csv, interim_sum.csv, fig_interim.png.
Errors: simulated counts only (sum over jobs of the counts). Decades without a finished job are listed, not guessed."""
import os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from ana import *
T=np.array([1.0079,1.4254,2.0159,2.8509,4.0318,5.7018,8.0636,11.4037,16.1275]); T=np.r_[T]; tc=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/early/tcomp.csv'); T=np.r_[tc.t.values,tc.t.values[-1]*2**.5]
SETS=dict(he=('eos/main','condor/main.sub','he_','3He, room'),no=('eos/main','condor/main.sub','no_','none, August set-up, room'),b4=('eos/main','condor/main.sub','b4_','B4C, room, assumed holder'),b4h=('eos/var2','condor/var2.sub','b4h_','B4C, room, measured holder'),cov=('eos/var2','condor/var2.sub','cov_','3He, wrap 2.0 mm + film, room'),oh=('eos/main','condor/main.sub','oh_','3He, old geometry'),on=('eos/main','condor/main.sub','on_','none, old geometry'),
 jn=('eos/july','condor/july.sub','jn_','none, July set-up, room'),ojn=('eos/july','condor/july.sub','ojn_','none, July set-up, no room'),w20=('eos/wrap','condor/wrap.sub','w20_','3He, wrap 2.0 mm, room'),ow20=('eos/wrap','condor/wrap.sub','ow20_','3He, wrap 2.0 mm, old geometry'))
K=['H','hard','trig','track','far']; out=[]; tm=[]
for s,(D,sub,pre,name) in SETS.items():
    J={t:j for t,j in jobs([sub]).items() if t.startswith(pre)}; A={}
    for t,j in J.items():
        A.setdefault((j['lo'],j['hi']),[0,np.zeros((len(T)-1,5))]); f=f'{D}/{t}_clu.root'
        if not os.path.exists(f): continue
        d=clu(f); q=A[j['lo'],j['hi']]; q[0]+=j['n']
        for i in range(len(T)-1): q[1][i]+=obs(d,T[i],T[i+1])[K].to_numpy(float)
    ok=[k for k in A if A[k][0]]; 
    if not ok: continue
    v=np.zeros((len(T)-1,5)); e=v.copy(); de=[]
    for k in ok: w=npulse(*k)/A[k][0]; v+=A[k][1]*w; e+=A[k][1]*w*w; de.append(f'{k[0]:g}')
    tot=v.sum(0); et=np.sqrt(e.sum(0)); out.append(dict(set=s,name=name,decades=len(ok),of=len(A),**{a:round(x,1) for a,x in zip(K,tot)},**{'e_'+a:round(x,1) for a,x in zip(K,et)}))
    for i in range(len(T)-1): tm.append(dict(set=s,t0=T[i],**dict(zip(K,v[i])),**{'e_'+a:x for a,x in zip(K,np.sqrt(e[i]))}))
o=pd.DataFrame(out); tm=pd.DataFrame(tm); o.to_csv('interim_sum.csv',index=False); tm.to_csv('interim_time.csv',index=False); print(o.to_string(index=False))
dat=dict(he=('H_3He','hard_3He'),no=('H_none','hard_none'),jn=('H_none','hard_none'),b4h=('H_B4C','hard_B4C')); n=len(T)-1
for s,(a,b) in dat.items():
    q=tm[tm.set==s]
    if len(q): print(s); print(pd.DataFrame(dict(t0=T[:-1].round(2),data_H=tc[a][:n].round(0),mc_H=q.H.round(0).values,e=q.e_H.round(0).values,r_H=(tc[a][:n]/q.H.values).round(2),data_h=tc[b][:n].round(0),mc_h=q.hard.round(0).values,eh=q.e_hard.round(0).values,r_h=(tc[b][:n]/q.hard.values).round(2))).to_string(index=False),'\nsum data',tc[a].sum().round(),tc[b].sum().round(),'ratio',(tc[a].sum()/q.H.sum()).round(2),(tc[b].sum()/q.hard.sum()).round(2))
fig,ax=plt.subplots(1,2,figsize=(10,4.2),sharex=True); x=np.sqrt(T[1:]*T[:-1]); lw=np.log(T[1:]/T[:-1]); C=dict(he='#c23b22',no='#2b5c8a',jn='#2b5c8a'); ne='jn' if (tm.set=='jn').any() else 'no'
for a,k,t in((ax[0],0,'plastic singles, 1.0–1.75 MeV'),(ax[1],1,'plastic singles, 3–7 MeV')):
    for s in('he',ne):
        a.plot(x,tc[dat[s][k]][:n]/lw,'o',color=C[s],label=('³He' if s=='he' else 'no target')+', data'); q=tm[tm.set==s]; c=K[k]; a.errorbar(x,q[c]/lw,q['e_'+c]/lw,color=C[s],ls='-',label=('³He' if s=='he' else 'no target')+(', Geant4 with room' if s!='no' else ', Geant4 with room, AUGUST set-up'))
    q=tm[tm.set=='oh']
    if len(q): a.errorbar(x,q[c]/lw,q['e_'+c]/lw,color=C['he'],ls=':',alpha=.7,label='³He, Geant4 old geometry')
    a.set(xscale='log',yscale='log',xlabel='time after the flash [ms]',ylabel='counts per pulse and per unit of ln t',title=t); a.grid(alpha=.25); a.set_xlim(1,20)
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_interim.png',dpi=150)
