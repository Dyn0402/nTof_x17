"""ion.py -- own plain sample (12B ions, Geant4 decay, all directions, births even in height) against the weighted three-part sample, class by class: weight per birth, kink, distance, trigger side, silent plastics, share of the capsule region. -> ion.csv; writes cache ion.parquet for pred2.py"""
import sys,os,glob; from pred import *; sys.argv=['x']; os.chdir(CR); import simobs as M; os.chdir('../ref5c'); H=os.getcwd()+'/sim/'
s=lambda t:np.sqrt(t*t+2*t*.511)*(t+.511)*(13.369-t)**2; t=np.linspace(0,13.369,20000); f35=s(t[t>3.5]).sum()/s(t).sum(); print('share of the spectrum above 3.5 MeV',round(f35,4),'maximum of the shape',s(t).max(),'(rejection uses 2320)')
for b in sorted(glob.glob(H+'*_n.txt')):
    b=b[:-6]
    if not os.path.exists(b+'_w.parquet'): e=pd.read_parquet(b+'_events.parquet'); pd.DataFrame(dict(event=e.event,wt=4*np.pi/3.6/f35,T=e.beta_ke.fillna(-1.))).to_parquet(b+'_w.parquet')
o=M.files; NM=dict(pl='plastic',wa='wall',li='liquid',ls='lsvessel')
M.files=lambda c,p: sorted(f[:-6] for f in glob.glob(H+f'ion_{NM[c]}_*_n.txt')) if p=='iso' else []
I=M.build(classes=tuple(c for c in NM if glob.glob(H+f'ion_{NM[c]}_*_n.txt'))); 
for c in CM: m=I.cls==c; I.loc[m,'w0']*=TOTB*CM[c]/FLD[c]
print('beta energy',I['T'].describe().round(2).to_dict()); I.to_parquet('ion.parquet')
S,w=load('flat'); R=[]
def obs(S,w,nm,c):
    r=np.random.default_rng(9); t=[smear(S[[f'p{q}{i}' for q in 'xy']].to_numpy(float)/S[[f'pz{i}']].to_numpy(float),S['arm'+i].to_numpy(),r) for i in '12']; P=[S[[f'g{q}{i}' for q in 'xyz']].to_numpy(float) for i in '12']; g=geom(P[0],t[0],P[1],t[1]); C=cells(g); k=C[RG]; o=(P[1][:,:2]-P[1][:,2:]*t[1])-(P[0][:,:2]-P[0][:,2:]*t[0]); q=lambda x:(lambda i:np.abs(x)[k][i][np.searchsorted(np.cumsum(w[k][i]),.68*w[k].sum())])(np.argsort(np.abs(x)[k])); ev=pd.factorize(S.f.astype(str)+S.part+'_'+S.event.astype(str))[0]; e=lambda m:np.sqrt((np.bincount(ev[m],w[m])**2).sum()); a=lambda x:np.average(np.asarray(x,float)[k],weights=w[k]); n=w[k].sum()**2/(w[k]**2).sum()
    r=dict(cls=c,s=nm,n=int(k.sum()),neff=n,weight=w[k].sum(),err=e(k),kx=1e3*q(t[1][:,0]-t[0][:,0]),ky=1e3*q(t[1][:,1]-t[0][:,1]),ox=q(o[:,0]),oy=q(o[:,1]),trig_in=a(S.trig_in),silent_out=a(S.pE_out<.65),silent_in=a(S.pE_in<.65),ke_out=a(S.ke_out),soft=a((S['T']<3.5)&(S['T']>=0)))
    for z in ('std_reg_in','std_abv_in','height_reg_in','doca_reg_in'): r[z]=100*w[C[z]].sum()/w[C['sb']].sum(); r['e_'+z]=100*e(C[z])/w[C['sb']].sum()
    return r
for c in ('pl','wa','li','ls',None):
    for nm,Z,W in (('weighted',S,w),('own plain',I,I.w0.to_numpy())):
        m=(Z.cls==c).to_numpy() if c else np.ones(len(Z),bool)
        if m.any(): R.append(obs(Z[m].reset_index(drop=True),W[m],nm,c or 'all'))
R=pd.DataFrame(R); R.to_csv('ion.csv',index=False); pd.set_option('display.width',250); print(R.set_index(['cls','s']).T.round(3).to_string())
