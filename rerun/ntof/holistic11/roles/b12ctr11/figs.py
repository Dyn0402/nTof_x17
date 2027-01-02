"""figs.py -- fig1_target.png (time and spectrum of pulses without an own-wall pulse, no target against 3He), fig2_atoms.png (late spectrum against the prediction that uses no fit)"""
from lib11 import *; import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); BL,OR,GY='#2a6fbb','#d9731a','#777777'
C,Lc=cosm(); GOOD=[0,1,3,4,5,6]; col=dict(none=(OR,'no target','o'),B4C=('#3a8f5c','B$_4$C','^'),prod=(BL,'$^3$He','s')); X={s:load(SETS[s]) for s in col if all(os.path.exists(f'run/q_{r}.json') for r in SETS[s])}; n0=lambda d:d[(d.gE<=WT)&d.bar.isin(GOOD)]
f,a=plt.subplots(1,2,figsize=(10.5,4.1)); e=np.arange(4,80,2.); T=[]
for s,(c,l,m) in col.items():
    if s not in X: continue
    D,Q,nb,_=X[s]; d=n0(D); d=d[(d.E>9)&(d.E<13)]; cz=((n0(C).E>9)&(n0(C).E<13)).sum()/Lc; ee=e[e<=(20 if s!='prod' else 80)]; h=np.histogram(d.t,ee)[0]; y=(h-cz*nb*2e-3)/Q/2; v=np.sqrt(h)/Q/2; a[0].errorbar(.5*(ee[1:]+ee[:-1]),y,v,fmt=m,ms=4,color=c,label=l); T+=[(s,.5*(p+q),u,w) for p,q,u,w in zip(ee[:-1],ee[1:],y,v)]
    if s=='prod': B=((d.t>42)&(d.t<79)).sum()/Q-cz*nb*.037/Q; B/=ex(42,79); t=np.linspace(4,79,200); a[0].plot(t,B/TAU*np.exp(-t/TAU),color=GY,lw=1.2,label='$^{12}$B, fixed after 42 ms')
a[0].set_yscale('log'); a[0].set_xlabel('time after the flash [ms]'); a[0].set_ylabel('pulses per ms and 7×10$^{12}$ protons'); a[0].set_title('9–13 MeV, no pulse in the own wall',fontsize=10.5); a[0].legend()
pd.DataFrame(T,columns=['set','t_ms','rate','err']).to_csv('fig1_time.csv',index=False)
G=pd.concat(pd.read_csv(f).assign(set=s) for s,f in(('none','target.csv'),)); g=G[(G.bars=='six')&(G.t0==7)]; bb=['3-5','5-8','8-13','9-13']; x=np.arange(4)
k=0
for s in('none','B4C','pre'):
    for cl,mk,fc in(('no wall','o',1),('wall','s',0)):
        q=g[(g.set==s)&(g.cls==cl)] if s in set(G['set']) else None
        pass
Z=pd.read_csv('target.csv'); cs=dict(none=OR,B4C='#3a8f5c',pre=BL); nm=dict(none='no target',B4C='B$_4$C',pre='$^3$He, 15 July (control)')
for i,s in enumerate(('none','B4C','pre')):
    for cl,mk in(('no wall','o'),('wall','s')):
        q=Z[(Z.set==s)&(Z.cls==cl)&(Z.bars=='six')]; 
        if not len(q): continue
        y=[];lo=[];hi=[]
        for b in bb: u=q[(q.band==b)&(q.e<.4)]; y.append(u[(u.t0==7)&(u.free==1)].x.iloc[0] if len(u[(u.t0==7)&(u.free==1)]) else np.nan); lo.append((u.x-u.e).min()); hi.append((u.x+u.e).max())
        y=np.array(y); xx=x+.22*(i-1)+(0 if mk=='o' else .07); a[1].errorbar(xx,y,[np.maximum(y-lo,0),np.maximum(hi-y,0)],fmt=mk,ms=5,color=cs[s],mfc=cs[s] if mk=='o' else 'white',label=nm[s] if mk=='o' else None)
a[1].axhline(1,color=GY,lw=1); a[1].set_xticks(x,[b.replace('-','–') for b in bb]); a[1].set_xlabel('energy in the plastic [MeV]'); a[1].set_ylabel('$^{12}$B part per proton, relative to production'); a[1].set_ylim(0,1.6); a[1].set_title('filled: no own-wall pulse; open: with one',fontsize=10.5); a[1].legend(loc='lower right',fontsize=9); f.tight_layout(); f.savefig('fig1_target.png',dpi=130)
D,Q,nb,_=X['prod']; L=D[(D.t>42)&(D.t<79)]; EB=np.arange(3,16.1,1.); w=nb*.037/Lc; f,a=plt.subplots(1,2,figsize=(10.5,4.1)); H=pd.read_csv('halo_cls.csv').set_index('cls'); O=[]
S={c:sim(c) for c in('caps',*CARB)}
for k,(wl,tt) in enumerate(((0,'no pulse in the own wall'),(1,'with a pulse in the own wall'))):
    h=lambda d,wt=None:np.histogram(d.E[(d.gE>WT)==bool(wl)],EB,weights=None if wt is None else d.w[(d.gE>WT)==bool(wl)])[0]
    y=(h(L)-w*h(C))/Q/ex(42,79); v=np.sqrt(h(L)+w*w*h(C))/Q/ex(42,79); m={c:h(S[c][0],1)/S[c][1] for c in S}; cap=700*m['caps']; sc_=sum(H.scattered[c]*m[c] for c in CARB); fl=sum(H.floor_talys[c]*m[c] for c in CARB); E=.5*(EB[1:]+EB[:-1])
    a[k].stairs(cap+sc_+fl,EB,color=BL,lw=1.8,label='sum (no fit)'); a[k].stairs(cap,EB,color=GY,lw=1.3,ls=':',label='capsule, 700 decays'); a[k].stairs(fl,EB,color=OR,lw=1.3,ls='--',label='neutrons from the floor'); a[k].stairs(sc_,EB,color='#3a8f5c',lw=1.3,ls='-.',label='scattered neutrons'); a[k].errorbar(E,y,v,fmt='o',ms=4,color='black',label='data after 42 ms'); a[k].set_yscale('log'); a[k].set_ylim(.005,80); a[k].set_xlabel('energy in the plastic [MeV]'); a[k].set_title(tt,fontsize=10.5); O.append(pd.DataFrame(dict(cls=tt,E=E,data=y,err=v,capsule=cap,scattered=sc_,floor=fl)))
a[0].set_ylabel('$^{12}$B pulses per MeV and 7×10$^{12}$ protons'); a[0].legend(loc='upper right',fontsize=9); f.tight_layout(); f.savefig('fig2_atoms.png',dpi=130); pd.concat(O).to_csv('fig2_atoms.csv',index=False)
