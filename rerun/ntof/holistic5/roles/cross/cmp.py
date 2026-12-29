"""cmp.py [ring lo hi] -- pulses and geometry of A-C crossing tracks away from the capsule: data (unrelated and cosmics subtracted) against the simulation, inner aim box and full isotropic source, births as used and flat in height, class weights as used and carbon. -> cmp.csv"""
import sys,os,json,numpy as np,pandas as pd; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; FAR='/media/ucla/work/ntof_pass2/holistic2/far/'; lo,hi=(float(x) for x in (sys.argv[1:3] or (20,200))); sys.argv=['x']; sys.path.insert(0,P2); os.chdir(P2)
import scint_cal_snap as SC; from model3 import spec,F12; LIVE=pd.read_csv('live2.csv').live_s.to_numpy(); BOFF=52.9*3600; off=pd.read_parquet('cache/pairs_off.parquet'); os.chdir(HERE)
S=pd.read_parquet('cache/sim.parquet'); D=pd.read_parquet('cache/dat.parquet'); g=lambda z:z[(z.vax>=lo)&(z.vax<hi)&(z.open>129.1)&(z.doca<20)&(z.vy.abs()<45)]; S,D=g(S).copy(),g(D); off=g(off[off.pair=='AC'])
F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; o=pd.read_parquet(FAR+'cache/off_AC.parquet'); C=pd.DataFrame(dict(z=o.z))
for i,a in enumerate('AC'):
    m=o[f'pa{i}'].to_numpy()*np.mean([F['PSS'+a]['1'],F['PSS'+a]['2']]); C['p'+a]=np.mean([SC.plastic_MeV(m,f'{a}{b}',period='beamoff')[0] for b in (1,2)],0); C['w'+a]=2*o[f'aa{i}']*np.array([F['WAL'+a][str(k)] for k in range(1,9)]).reshape(4,2).mean(1)[o[f'g{i}']]
    C['o'+a]=m>np.mean([SC.edge(f'{a}{b}') for b in (1,2)])
C=C[(C.wA>30)&(C.wC>30)&(C.oA|C.oC)]; A1=C.z<0; T=pd.DataFrame(dict(pE_in=np.where(A1,C.pA,C.pC),pE_out=np.where(A1,C.pC,C.pA),mv_in=np.where(A1,C.wA,C.wC),mv_out=np.where(A1,C.wC,C.wA),ov_in=np.where(A1,C.oA,C.oC).astype(float),ov_out=np.where(A1,C.oC,C.oA).astype(float))); T['trig_in']=T.ov_in/(T.ov_in+T.ov_out)
def obs(z,w):
    f=lambda x,m=None:(w*x).sum()/w.sum() if m is None else (w*x*m).sum()/(w*m).sum(); q=lambda c,p:(lambda i:z[c].to_numpy()[i][np.searchsorted(np.cumsum(w[i]),p*w.sum())])(np.argsort(z[c].to_numpy()))
    a,b=z.pE_in.to_numpy(),z.pE_out.to_numpy(); r=dict(trig_in=f(z.trig_in.to_numpy(float)),over_in=f(z.ov_in.to_numpy(float)),over_out=f(z.ov_out.to_numpy(float)),silent_in=f(a<.65),silent_out=f(b<.65),both=f((a>.65)&(b>.65)))
    for n,x in (('in',a),('out',b)): r[f'E{n}|over']=f(x,x>2.6); r[f'E{n}>6|over']=f(x>6,x>2.6); r[f'E{n} .65-2.6']=f((x>.65)&(x<2.6))
    r['Esum']=f(a+b); r['Esum<4']=f(a+b<4); r['Esum>8']=f(a+b>8); r['wall_in']=q('mv_in',.5); r['wall_out']=q('mv_out',.5); return r
def kin(z,w,y_in): return {}
R=[]; Y=[]
for lab,sl in (('8-26',(0,1)),('26-76',(2,))):
    x=D[D.inn&D.w.isin(sl)]; u=D[D.off&D.w.isin(sl)]; nc=len(off)*sum(LIVE[s] for s in sl)/BOFF; X=pd.concat([x,u,T]); w=np.r_[np.ones(len(x)),-np.full(len(u),16/450),-np.full(len(T),nc/len(T))]; rg=np.random.default_rng(1); b=obs(X,w); B=pd.DataFrame([obs(X,w*rg.poisson(1,len(w))) for _ in range(100)]).std(); R.append(dict(win=lab,s='data',n=len(x),cos=nc,**b)); R.append(dict(win=lab,s='+-',**B))
    sp=spec(S['T'].to_numpy(),F12[1 if len(sl)==2 else 2]); h={}
    for c,q in S.groupby('cls'): pass
    pts={c:pd.read_csv(f'{P2}/pts_{n}.csv').y_mm.to_numpy() for c,n in dict(pl='plastic',wa='wall',li='liquid',ls='lsvessel').items()}; fl=np.ones(len(S))
    for c,y in pts.items(): e=np.linspace(y.min()-1e-6,y.max()+1e-6,16); m=(S.cls==c).to_numpy(); hh=np.histogram(y,e)[0]; ref=np.histogram(np.random.default_rng(1).uniform(-150 if c=='pl' else -250,150 if c=='pl' else 250,10**6),e)[0] if c in('pl','wa') else None; f=(ref/ref.sum())/(np.maximum(hh,1)/hh.sum()) if ref is not None else None; fl[m]=f[np.clip(np.digitize(S.by[m],e)-1,0,14)] if f is not None else np.exp(-.005*(S.by[m]-np.log(np.mean(np.exp(-.005*y)))/-.005))
    cw=S.cls.map(dict(pl=1.,wa=.25/.452,li=2.164/1.62,ls=.827/.624)).to_numpy(); S['fl']=fl; w0=S.w0.to_numpy()*sp; inn=(S.part=='in').to_numpy()
    for n,k in (('aim box',w0*inn),('all dir',w0),('all, flat',w0*fl),('all, flat, carbon',w0*fl*cw),*[('all, flat '+c,w0*fl*(S.cls==c).to_numpy()) for c in ('pl','wa','li','ls')]): m=k>0; R.append(dict(win=lab,s=n,n=int(m.sum()),share=k.sum()/w0.sum(),ke=(k*S.ke_out).sum()/k.sum(),**obs(S[m],k[m])))
R=pd.DataFrame(R).set_index(['win','s']); R.T.to_csv(f'cmp_{lo:.0f}_{hi:.0f}.csv'); pd.set_option('display.width',250); print(R.round(3).T.to_string())
