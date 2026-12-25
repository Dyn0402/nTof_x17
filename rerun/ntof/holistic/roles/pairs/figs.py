import sys; sys.argv=['c2.py','both']; from c2 import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','legend.frameon':False})
CB,CO,CG,CR='#2a6fbb','#d9822b','#8a8a8a','#b5453c'; D=pd.read_csv('dt0_fit_b.csv'); Q=pd.read_csv('q2_data.csv')
def save(f,n): f.tight_layout(); f.savefig(n,dpi=150); plt.close(f)
# 1 same-chamber
PR={'A':(.304*.96,.040*.96+.02),'C':(.242*.84*1.07,.02)}; f,ax=plt.subplots(1,2,figsize=(9.6,4.6),sharey=True)
for x,a in zip(ax,'AC'):
    d=D[(D.arm==a)&(D.win!='12-25')]; lo,hi=np.array([list(map(int,w.split('-'))) for w in d.win]).T; x.errorbar((lo+hi)/2,d.prompt,d.prompt_err,(hi-lo)/2,'o',c='#222',ms=4,label='data: prompt second tracks'); y,e=PR[a]; x.axhspan(y-e,y+e,color=CB,alpha=.25,lw=0); x.axhline(y,color=CB,label=r'Geant4 $^{12}$B in the capsule, digitised'); q=Q[(Q.arm==a)&~Q.win.isin(['12-25','20-25'])]; lo,hi=np.array([list(map(int,w.split('-'))) for w in q.win]).T
    x.errorbar((lo+hi)/2,q.capture_pairs,q.err,fmt='s',mfc='w',c=CO,ms=5,label='data: capture part alone'); x.set(xlabel='time since the flash [ms]',title=f'chamber {a}',ylim=(0,2.3),xscale='log',xticks=[5,10,20,50],xticklabels=[5,10,20,50])
ax[0].set_ylabel('events with a prompt second track [% of tracked]'); ax[0].legend(loc='upper right'); save(f,'fig_same_chamber_time.png')
# 2 dca
H=pd.read_csv('h7_bins.csv'); f,ax=plt.subplots(1,2,figsize=(9.6,4.6),sharey=True)
for x,a in zip(ax,'AC'):
    d=H[(H.arm==a)&(H['var']=='dca1')]; i=np.arange(len(d)); s=d.acc+d.sim12B; far=d.inward*(.43/1.80 if a=='A' else .36/1.64); x.bar(i,d.acc,color=CG,alpha=.6,label='unrelated tracks (mixing)'); x.bar(i,d.sim12B,bottom=d.acc,color=CB,alpha=.5,label=r'Geant4 capsule $^{12}$B'); x.bar(i,far,bottom=s,color=CO,alpha=.6,label='source outside the chambers'); x.errorbar(i,d.data,d.err,fmt='o',c='#222',ms=4,label='data, 25 to 76 ms'); x.set_xticks(i,[f'{int(l)}-{int(h)}' for l,h in zip(d.lo,d.hi)]); x.set(xlabel='distance of the nearer track from the source [mm]',title=f'chamber {a}')
ax[0].set_ylabel('two-track events per $10^5$ tracked events'); ax[0].legend(); save(f,'fig_pairs_dca.png')
# 3 opening angle, signal cuts
C2=pd.read_csv('cross_counts_both.csv'); E=np.arange(0,181,10.); f,ax=plt.subplots(1,2,figsize=(9.6,4.6)); rows=[]
for x,ps,ti in ((ax[0],('AC',),'A-C (opposite chambers)'),(ax[1],('AD','CD'),'A-D and C-D (adjacent chambers)')):
    dt=np.zeros(18); ac=np.zeros(18); co=np.zeros(18); th=np.zeros(18)
    for p in ps:
        j=J[(J.pair==p)&(J.ms>=25)]; dt+=np.histogram(j.open[sig(j)],E)[0]; m=mixing(p[0],p[1],25,76); r=C2[(C2.pair==p)&(C2.lo==25)&(C2.cut=='signal')].iloc[0]; h=np.histogram(m.open[sig(m)],E)[0]; ac+=h/h.sum()*r.accid; k=K[K.pair==p]; k0=np.histogram(k.open[sig(k)],E)[0]; pr=C2[(C2.pair==p)&(C2.lo==25)&(C2.cut=='prompt')].iloc[0]
        if p=='AC': sbd=pd.read_csv('opening_AC_sideband.csv').query('lo_ms==25'); th[11:]+=sbd.through.to_numpy()
        else: g=pd.read_csv('g4_cross.csv').query('sample=="12B capsule" and pair==@p').iloc[0]; h=np.histogram(m.open[base(m)&(m.doca<20)],E)[0]; th+=h/h.sum()*g.sig_per1e5*r.tracked/1e5
    c=(E[1:]+E[:-1])/2; x.bar(c,ac,10,color=CG,alpha=.6,label='unrelated tracks'); x.bar(c,co,10,bottom=ac,color=CR,alpha=.6,label='cosmics' if ps!=('AC',) else None); x.bar(c,th,10,bottom=ac+co,color=CO if ps==('AC',) else CB,alpha=.5,label='through-going (side band, with cosmics)' if ps==('AC',) else r'Geant4 capsule $^{12}$B (rate)'); x.errorbar(c,dt,np.sqrt(dt),fmt='o',c='#222',ms=4,label='data, 25 to 76 ms'); x.axvline(109,c='#666',ls=':'); x.set_ylim(0,72); x.set(xlabel='opening angle [deg]',ylabel='pairs per 10 deg',title=ti,xlim=(40,180)); x.legend(loc='upper left'); print(ti,'data',dt.sum(),'>110',dt[11:].sum(),'expected',(ac+co+th).sum(),(ac+co+th)[11:].sum()); rows+= [dict(topo=ti,lo=E[i],data=dt[i],accid=ac[i],cosmic=co[i],related=th[i]) for i in range(18)]
pd.DataFrame(rows).to_csv('opening_angle.csv',index=False); save(f,'fig_opening_angle.png')
# 4 summary
S=[('same chamber A, late',1.58,.25),('same chamber C, late',2.0,.25),('wall groups, arm A (calo)',1.44,.10),('wall groups, arm B (calo)',1.47,.10),('wall groups, arm C (calo)',1.35,.10),('wall groups, arm D (calo)',1.30,.10),('captures, chamber A',1.44,.33),('captures, chamber C',1.11,.21)]
f,x=plt.subplots(figsize=(7.5,4.8)); i=np.arange(len(S))[::-1]; x.errorbar([s[1] for s in S],i,xerr=[s[2] for s in S],fmt='o',c='#222'); x.set_yticks(i,[s[0] for s in S]); x.axvline(1,c=CB); x.set(xlabel='second particles: data / Geant4',xlim=(.6,2.6)); save(f,'fig_ratio_summary.png'); pd.DataFrame(S,columns=['sample','ratio','err']).to_csv('ratio_summary.csv',index=False)
# 5 expected signal
Z=pd.read_csv('q4_time.csv'); Z=Z[Z.hi<=74]; f,x=plt.subplots(figsize=(7.5,4.8)); w=Z.hi-Z.lo
for y,l,c in ((Z.M1_live+Z.E0_live,'IPC pairs made while the DAQ was live',CB),(Z.M1_AC+Z.M1_ADCD+Z.E0_AC+Z.E0_ADCD,'IPC reconstructed in two chambers',CO),(Z.X17_live,'X17 made while live',CR),(Z.X17_AC+Z.X17_ADCD,'X17 reconstructed',CG)): x.stairs(y/w,np.r_[Z.lo,Z.hi.iloc[-1]],color=c,label=l,lw=1.8)
sg=C2[(C2.cut=='signal')].groupby(['lo','hi']).data.sum().reset_index(); x.errorbar((sg.lo+sg.hi)/2,sg.data/(sg.hi-sg.lo),np.sqrt(sg.data)/(sg.hi-sg.lo),(sg.hi-sg.lo)/2,'o',c='#222',ms=4,label='data: pairs that pass the signal cuts'); x.set(xscale='log',yscale='log',xlabel='time since the flash [ms]',ylabel='events in the data set per ms',ylim=(1e-7,3e3)); x.legend(fontsize=9,ncol=1); save(f,'fig_expected_signal.png')
