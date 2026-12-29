"""figs.py -- figures of FINDINGS.txt"""
from resp import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); B1,O1,G1,V1='#1f6fb4','#d1571b','#2b8a5a','#8a4fa3'; sv=lambda f,n:(f.tight_layout(),f.savefig(n,dpi=140),plt.close(f))
D=pd.read_csv('scanres.csv')
f,ax=plt.subplots(2,4,figsize=(13,7.2),sharey=True)
for a,b in zip(ax.flat,BARS):
    d=D[D.bar==b]; r=S.loc[b]
    for run,c,l,Rf in((224466,B1,'passive split, 16 July',1.),(224489,O1,'fan-out, 17 July',r.R)): q=d[d.run==run]; a.plot(q.x,q.m/q.x,'o',ms=2.6,color=c,alpha=.6,label=l); x=np.geomspace(15,3000,200); a.plot(x,Rf*fS(x/Rf,r.s,r.p,r.q)/x,color=c,lw=1.3)
    a.set_xscale('log'); a.set_xlim(15,2500); a.set_ylim(.25,1.1); a.set_title(b,loc='left'); 
ax[0,0].legend(markerscale=2,fontsize=9); [a.set_xlabel('linear pulse height at the digitiser [mV]') for a in ax[1]]; [a.set_ylabel('measured / linear') for a in ax[:,0]]; sv(f,'fig_scan.png')
C=pd.read_csv('curves.csv'); f,ax=plt.subplots(2,4,figsize=(13,7.2),sharey=True,sharex=True); E=np.linspace(.3,12,100)
for a,b in zip(ax.flat,BARS):
    for p,c,l in(('none',G1,'no target, 9-10 July'),('pre',B1,'B4C and first 3He, 14-16 July'),('jul18',V1,'18-19 July'),('prod',O1,'production')): a.plot(E,mV(E*LE,b,p)/(E*LE*G[PER[p][0]][b]),color=c,label=l,lw=1.7)
    a.set_title(b,loc='left'); a.set_ylim(.5,1.03)
ax[0,0].legend(fontsize=9,loc='lower left'); [a.set_xlabel('electron energy [MeV]') for a in ax[1]]; [a.set_ylabel('response / linear') for a in ax[:,0]]; sv(f,'fig_curves.png')
t=pd.read_csv('tail.csv'); t=t[t.t=='1-20 ms']; f,ax=plt.subplots(1,2,figsize=(10.5,4.3),sharey=True)
for a,(n,l) in zip(ax,(('old','old response'),('new','tube law'))):
    for run,c,o,lab in((224457,B1,-.08,'run 224457, before production'),(224570,O1,.08,'run 224570, production')): q=t[(t.resp==n)&(t.run==run)].set_index('bar').loc[BARS]; a.errorbar(np.arange(8)+o,q['tail'],q.e,fmt='o',color=c,label=lab)
    a.set_xticks(range(8),BARS); a.set_title(l,loc='left'); a.set_ylim(0,.3); a.set_xlabel('plastic bar')
ax[0].set_ylabel('counts 7-9 MeV / counts 5-7 MeV'); ax[0].legend(fontsize=9); sv(f,'fig_tail.png')
M=pd.read_csv('muon_final.csv'); f,ax=plt.subplots(1,2,figsize=(10.5,4.3),sharey=True); col=[B1,O1,G1,V1,'#555555','#b8860b','#c2185b','#00838f']
for a,(w,l) in zip(ax,(('linear','straight response'),('tube','tube law'))):
    for b,c in zip(BARS,col): q=M[(M.which==w)&(M.ws==1)&(M.bar==b)]; a.errorbar(q.E,q.ratio,q.err,fmt='o-',ms=3.5,lw=1.2,color=c,label=b)
    a.axhline(1,color='k',lw=.7); a.set_title(l,loc='left'); a.set_xlabel('energy of the muon quantile [MeV]'); a.set_ylim(.55,1.15)
ax[0].set_ylabel('pulse height, data / Geant4'); ax[0].legend(ncol=2,fontsize=9); sv(f,'fig_muon.png')
R=pd.read_csv('early2.csv'); W=['h34','h45','h57','h79']; f,ax=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
for a,(p,l) in zip(ax,(('none','no target'),('B4C','B4C'),('3He','3He'))):
    for v,c,o in(('old','#888888',-.05),('new',O1,.05)): q=R[(R.v==v)&(R.per==p)].set_index('win').loc[W]; a.errorbar(np.arange(4)+o,q.ratio_lead,q.stat,fmt='o-',color=c,label={'old':'old response','new':'tube law'}[v])
    a.axhline(1,color='k',lw=.7); a.set_xticks(range(4),['3-4','4-5','5-7','7-9']); a.set_xlabel('plastic energy [MeV]'); a.set_title(l,loc='left'); a.set_ylim(0,3.4)
ax[0].set_ylabel('data / Geant4, 1-20 ms (lead edge)'); ax[0].legend(); sv(f,'fig_early.png')
