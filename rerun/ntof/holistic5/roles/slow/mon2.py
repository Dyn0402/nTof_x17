"""mon.py -- 478 keV photons of the B4C disc as a monitor of the slow beam against time. Window .20-.30 MeV, continuum taken from .42-.60 MeV with the W/S ratio of the run without target. Geant4: my runs without room, cluster threshold .1 MeV. -> mon.csv"""
import os,sys; R4='/media/ucla/work/ntof_pass2/holistic4/'; os.chdir(R4+'response'); src=open('early2.py').read(); src=src[:src.index('MS={n:')].replace("H=os.getcwd()+'/'",f"H='{R4}response/'"); exec(src); os.chdir('/media/ucla/work/ntof_pass2/holistic5/slow'); import glob,uproot
m=mnew(); TM=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,17,19.95]); W=(.20,.30); SB=(.42,.60)
def raw(per,b,E):
    D=np.zeros(len(TM)-1); N=D.copy(); Q=0
    for r in RUN[per]:
        z=np.load(H3+f'ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']; C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.diff(np.array([np.interp(np.log(TM),np.log(TE),C[:,k]) for k in range(400)]).T,axis=0); e=m(np.array(E,float),b,per); N+=[np.diff(np.interp(e,AE,np.r_[0,np.cumsum(k)]))[0] for k in h]; Q+=float(z['Q_'+b[0]])
    return N/Q,np.sqrt(N)/Q
X=defaultdict(list); n=0; ww=defaultdict(list)
for f in sorted(glob.glob('sim/m478_*_clu.root')+glob.glob('sim/late_*_clu.root')):
    i=int(f.split('_')[-2]); LT='late_' in f
    if LT:
        a=uproot.open(f)['clu'].arrays(['p','arm','t','kind','Z','E0'],library='np'); k=(a['E0']>=.0035)&(a['E0']<.03)
        for c in ('p','arm','t','kind','Z','E0'): X[c].append(a[c][k])
        continue
    if i>10 and not os.path.exists(f'logs/m478_{i}.log'): continue
    if 'Run Summary' not in open(f'logs/m478_{i}.log').read(): continue
    a=uproot.open(f)['clu'].arrays(['p','arm','t','kind','Z','E0'],library='np'); n+=300000 if i<10 else 2500000
    for k in a: X[k].append(a[k])
X={k:np.concatenate(v) for k,v in X.items()}; NL=ana.npulse(.0035,.03); F=n/ana.npulse(.001,.6); inl=(X['E0']>=.0035)&(X['E0']<.03); w=np.where(inl,1/(F+4.5e6/NL),1/F); ms=X['t']/1e6; rng=np.random.default_rng(3); is5=(X['Z']==5)&(X['kind']==2); print('neutrons',n,'per pulse',ana.npulse(.001,.6),'clusters',len(ms),'from B',is5.sum())
O=[]
for b in BARS:
    print(b,'mV at .2 .3 .42:',m(np.array([.2,.3,.42]),b,'B4C').round(1),'none',m(np.array([.2,.3,.42]),b,'none').round(1))
    dw,ew=raw('B4C',b,W); ds,es=raw('B4C',b,SB); nw,_=raw('none',b,W); ns,_=raw('none',b,SB); r=nw/ns
    q=(X['arm']=='DBAC'.index(b[0]))&(X['p'][:,int(b[1])-1]>1e-3); e=X['p'][q,int(b[1])-1]; g=np.zeros(len(TM)-1); gs=g.copy(); g5=g.copy()
    for _ in range(8): s=smear(e,rng.normal(size=q.sum()),*RP.ab(b)); f=lambda k,u: np.histogram(ms[q][k&(s>u[0])&(s<u[1])],TM,weights=w[q][k&(s>u[0])&(s<u[1])])[0]/8; al=np.ones(len(s),bool); g+=f(al,W); gs+=f(al,SB); g5+=f(is5[q],W)
    for j in range(len(TM)-1): O.append(dict(bar=b,t0=TM[j],t1=TM[j+1],data=dw[j],edata=ew[j],side=ds[j],eside=es[j],rnone=r[j],G4=g[j],G4side=gs[j],G4B=g5[j],eG4=np.sqrt(g[j]*w[q][(ms[q]>=TM[j])&(ms[q]<TM[j+1])].mean() if g[j]>0 else 0)))
O=pd.DataFrame(O); O.to_csv('mon2.csv',index=False)
if __name__=='__main__':
    pd.set_option('display.width',220); P_=lambda c:O.pivot(index='bar',columns='t0',values=c)
    print('W/S without target'); print(P_('rnone').round(2)); print('side/window B4C data'); print((P_('side')/P_('data')).round(3)); print('G4 side/window'); print((P_('G4side')/P_('G4')).round(3))
    good=['A1','A2','B2','C1','D1']
    for nm,rr in(('W/S 1.0',1.),('W/S 1.5',1.5),('W/S 2.0',2.)):
        M=(P_('data')-rr*P_('side'))/(P_('G4')-rr*P_('G4side')); print(nm); print(M.round(2).to_string()); s=M.div(M[[3.6,5.0,7.0]].mean(axis=1),axis=0); print('good bars, relative to 3.6-9 ms',s.loc[good].mean().round(3).to_dict(),'rms',s.loc[good].std().round(3).to_list()); print('sum good/G4',((P_('data')-rr*P_('side')).loc[good].sum()/(P_('G4')-rr*P_('G4side')).loc[good].sum()).round(3).to_list())
    print('stat err G4',(P_('eG4')/P_('G4')).round(3).to_string())
