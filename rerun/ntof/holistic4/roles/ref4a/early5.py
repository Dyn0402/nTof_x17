"""early5.py -- own early comparison, singles 1-20 ms per bar, old and new plastic response, data / Geant4 from the room cluster files. Test: does the new curve make the eight bars agree better? Two assumptions for runs at other voltage: compression at fixed mV, or at fixed light. -> early5.csv"""
import os,sys,numpy as np,pandas as pd,uproot
H3='/media/ucla/work/ntof_pass2/holistic3/'; HERE=os.getcwd()+'/'; sys.path[:0]=[H3+'room']; import ana; from ntof_calorimetry import scint_cal as S
new=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); nob=pd.read_csv('../spec/resp_9_K.csv').set_index('bar'); old=S.P; GN=pd.read_csv(H3+'ref3/room2/gains_c.csv').set_index(['per','bar']).H; BARS=[a+b for a in 'ABCD' for b in '12']; print(GN.unstack('per').round(3).to_string())
def K(p,L): return np.where(L<p.L0,p.k*L,p.k*(p.L0+(L-p.L0)/(1+p.c*np.maximum(L-p.L0,0))))
f={'old':lambda b,L:old.k[b]*L/(1+old.c[b]*L),'new':lambda b,L:K(new.loc[b],L),'no12B':lambda b,L:K(nob.loc[b],L)}; w={'old':old,'new':new,'no12B':new}
RUN={'none':[224345,224347,224353],'B4C':[224450,224452],'3He':[224457]}; FR={'none':.154,'B4C':.314,'3He':.9}; ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); T0,T1,L0,L1=1.0079,19.95,32.,79.; EB=np.array([1,1.75,3,4,5,6,7,8.])
def cnt(rs,b,mv,t0,t1):
    n=0.;q=0.
    for r in rs: z=np.load(H3+f'ref3/room2/r_{r}.npz'); u,v=np.searchsorted(z['TE'],[t0,t1]); n=n+np.diff(np.interp(mv,z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))])); q+=float(z['Q_'+b[0]])
    return n/q,n/q/q,z['TE'][u],z['TE'][v]
RW=pd.read_csv(H3+'xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in RW.index: LU[z]=RW.loc[z].to_numpy()
SETS={'none':('nplate','nplate','npn_'),'B4C':('b4n','b4n','b4n_'),'3He':('nplate','nplate','nph_')}; R=[]; rng=np.random.default_rng(5)
for per,(d,sub,pre) in SETS.items():
    Dd=H3+f'room/eos/{d}/'; J={t:j for t,j in ana.jobs([H3+f'room/condor/{sub}.sub']).items() if t.startswith(pre) and os.path.exists(Dd+t+'_clu.root')}; n={}; X=[]
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items():
        a=uproot.open(Dd+t+'_clu.root')['clu'].arrays(['p','arm','t','kind','Z'],library='np'); m=(a['t']>T0*1e6)&(a['t']<T1*1e6)&(a['kind']!=3)&(a['p'].max(1)>.3); wt=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; X.append(np.c_[a['p'][m],a['arm'][m],a['kind'][m],a['Z'][m],np.full(m.sum(),wt)])
    X=np.concatenate(X); print(per,len(J),'files',len(X))
    for b in BARS:
        q=X[(X[:,2]=='DBAC'.index(b[0]))&(X[:,int(b[1])-1]>.2)]; e=q[:,int(b[1])-1]; wt=q[:,5]*np.where(q[:,3]==1,LU[q[:,4].astype(int),np.minimum((e*2).astype(int),23)],1.)
        for md in f:
            m=0;v=0
            for _ in range(8): h=S._pearson(e,rng.normal(size=len(e)),w[md].a[b],w[md].b[b]); m=m+np.histogram(h,EB,weights=wt)[0]/8; v=v+np.histogram(h,EB,weights=wt**2)[0]/8
            for sat in('mV','light'):
                mv=(lambda g:f[md](b,EB*g)) if sat=='mV' else (lambda g:g*f[md](b,EB)); D,V,_,_=cnt(RUN[per],b,mv(GN[per,b]),T0,T1); L,VL,l0,l1=cnt([224570],b,f[md](b,EB*GN['prod',b]) if sat=='mV' else GN['prod',b]*f[md](b,EB),L0,L1); D=D-FR[per]*ex(T0,T1)/ex(l0,l1)*L
                for i in range(len(EB)-1): R.append(dict(per=per,bar=b,resp=md,sat=sat,lo=EB[i],d=D[i],vd=V[i],m=m[i],vm=v[i]))
R=pd.DataFrame(R); R.to_csv('early5.csv',index=False)
h=R[R.lo.between(3,6)].groupby(['sat','per','resp'])[['d','m','vd','vm']].sum(); h['r']=h.d/h.m; print(h.r.unstack().round(3)); h=R[R.lo==1].groupby(['sat','per','resp'])[['d','m']].sum(); print('soft',(h.d/h.m).unstack().round(3))
for lohi in((3,6),(5,6)):
    g=R[(R.sat=='mV')&R.lo.between(*lohi)].groupby(['per','resp','bar'])[['d','m','vd','vm']].sum(); g['r']=g.d/g.m; g['e']=g.r*np.sqrt(g.vd/g.d**2+g.vm/g.m**2); print(lohi,'per bar data/G4'); print(g.r.unstack('bar').round(2).to_string()); print(g.e.unstack('bar').xs('new',level='resp').round(2).to_string())
    for k,x in g.groupby(['per','resp']): wt=1/(x.e**2+(.03*x.r)**2); mu=(wt*x.r).sum()/wt.sum(); print(k,'mean %.2f chi2 between bars %.1f/7, rms %.3f'%(mu,(wt*(x.r-mu)**2).sum(),x.r.std()/x.r.mean()))
