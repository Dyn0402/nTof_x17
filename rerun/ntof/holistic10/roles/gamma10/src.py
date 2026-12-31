"""src: photons of captures, element by element, from four sources -> binary files for the Geant4 gun (G10_SRC).
 M measured lines (CapGam/ENSDF, sigma x abundance; Pb: EGAF), every line drawn independently with its intensity; G list of 11.4.3 captures; O list of 11.2.1 captures; E EGAF adopted lines; N ENDF/B-VIII.0
 Al: measured cascade (as in production) in all; H: 2.223 MeV. Elements without data in a source: list of 11.4.3.
 src.py <target> <seed> <events per source> <sources>"""
import sys,os,glob,numpy as np,pandas as pd,uproot
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic10/gamma10'); from refs import *
T='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/gamma10/'; C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'
s_=open('/media/ucla/work/ntof_pass2/holistic3/ref3/room2/build.py').read(); exec(s_[s_.index('REG=['):s_.index("if __name__")])
SET={'3he':('a3_*','new_3He_141','new_E_3He_24'),'none':('an_*','new_none_171','new_E_none_42'),'b4c':('ab_*','new_B4C_224','new_E_none_42')}
def inwin(t): return (t>1.008)&(t<20)
def points(tg):
    """capture points with weights that give the ROOM1231 captures (1-20 ms) per region and element"""
    pat,a,b=SET[tg]; P=[]
    for f in sorted(glob.glob(T+f'run/{pat}_clu.root')):
        x=uproot.open(f)['cap'].arrays(library='pd'); v=pd.read_csv(f.replace('_clu.root','_vols.csv')).set_index('vol'); x['name']=x.vol.map(v.name); x['tag']=x.vol.map(v.tag); P.append(x)
    P=pd.concat(P,ignore_index=True); P=P[inwin(P.t/1e6)].reset_index(drop=True); u=P[['name','tag']].drop_duplicates(); r={(n,t):region(n,t) for n,t in u.itertuples(index=False)}; P['reg']=[REG.index(r[k]) for k in zip(P.name,P.tag)]
    Q=[]
    for f in(a,b):
        t=pd.read_parquet(C+f+'_tal.parquet'); t=t[t.kind==1]; l=np.log(1e-3*10**((t.tb.to_numpy()-1)/8)); W=np.log(10)/8; fr=np.clip((np.minimum(np.log(20),l+W)-np.maximum(np.log(1.008),l))/W,0,1); t=t.assign(c=t.nw*fr); u=t[['name','tag']].drop_duplicates(); r={(n,g):region(n,g) for n,g in u.itertuples(index=False)}; t['reg']=[REG.index(r[k]) for k in zip(t.name,t.tag)]; Q.append(t.groupby(['reg','Z']).c.sum())
    c=Q[0].add(Q[1],fill_value=0); n=P.groupby(['reg','Z']).size(); w=(c/n); P['W']=[w.get(k,0.) for k in zip(P.reg,P.Z)]; P['W']=P.W.fillna(0.); return P,c,n
def tally(f):
    t=pd.read_parquet(C+f+'_tal.parquet'); t=t[t.kind==1]; l=np.log(1e-3*10**((t.tb.to_numpy()-1)/8)); W=np.log(10)/8; fr=np.clip((np.minimum(np.log(20),l+W)-np.maximum(np.log(1.008),l))/W,0,1); t=t.assign(c=t.nw*fr); u=t[['name','tag']].drop_duplicates(); r={(n,g):region(n,g) for n,g in u.itertuples(index=False)}; t['reg']=[REG.index(r[k]) for k in zip(t.name,t.tag)]; return t
HALO={'3he':'eh_*','none':'eh_*','b4c':'eh_*'}
def points2(tg,halo=False,thermal=False):
    """as points(), normalised per volume and element (volumes with fewer than 5 points pooled per region and element), beam and halo separate"""
    pat,a,b=SET[tg]; P=[]
    for f in sorted(glob.glob(T+f'run/{HALO[tg] if halo else pat}_clu.root')):
        x=uproot.open(f)['cap'].arrays(library='pd'); v=pd.read_csv(f.replace('_clu.root','_vols.csv')).set_index('vol'); x['name']=x.vol.map(v.name); x['tag']=x.vol.map(v.tag); P.append(x)
    P=pd.concat(P,ignore_index=True); P=P[inwin(P.t/1e6)].reset_index(drop=True); u=P[['name','tag']].drop_duplicates(); r={(n,t):region(n,t) for n,t in u.itertuples(index=False)}; P['reg']=[REG.index(r[k]) for k in zip(P.name,P.tag)]
    t=tally(b if halo else a); t=t[t.lo<.01] if thermal else t; n=P.groupby(['name','Z']).size(); big=set(n[n>=5].index); P['key']=[k if k in big else 'rest' for k in zip(P.name,P.Z)]; t['key']=[k if k in big else 'rest' for k in zip(t.name,t.Z)]
    P['key']=[str((k,g,z)) for k,g,z in zip(P.key,P.reg,P.Z)]; t['key']=[str((k,g,z)) for k,g,z in zip(t.key,t.reg,t.Z)]; c=t.groupby('key').c.sum(); m=P.groupby('key').size(); P['W']=P.key.map(c/m).fillna(0.); print(tg,'halo' if halo else 'beam','points',len(P),'captures',round(c.sum()),'without points',round(c[~c.index.isin(m.index)].sum(),1)); return P
def lists(src,z):
    """('lines',E,I) or ('list',arrays)"""
    G=lambda d:('list',[np.array(l.split(',')[4:],float)/1e3 for l in open(f'{H}spectra_g4/{d}/z{z}.csv') if l[0]!='A' and len(l.split(','))>4])
    if z==1: return('lines',np.array([2.2232]),np.array([1.]))
    if not os.path.exists(f'{H}spectra_g4/o114/z{z}.csv'): return G('o114') if False else None
    if z==13 or src=='G': return G('o114')
    if src=='O': return G('o112')
    if src=='S': h=g4(H+'spectra_g4/o114',z)[0]
    else:
        h=None
        if src=='E' or z==82: q=egaf(z); h=q[0] if q else None
        elif src=='N': q=natural(z,endf_iso); h=q[0] if q else None
        if h is None and z in ISO: q=natural(z,CG); h=q[0] if q else None
        if h is None: return G('o114')
    k=h>0; return('lines',mid[k],h[k])
def draw(L,n,r):
    if L[0]=='list': i=r.integers(0,len(L[1]),n); return [L[1][j] for j in i]
    E,I=L[1],L[2]; k=np.floor(I).astype(int); m=r.random((n,len(E)))<(I-k); return [np.r_[E[a],np.repeat(E,k)] if k.any() else E[a] for a in m]
if __name__=='__main__':
    tg,seed,N,S=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; HL=seed>=50; P=points2(tg,HL,S=='F' and not HL); c=P.W; n=P.W; r=np.random.default_rng(seed)
    print(tg,'points',len(P),'captures ROOM1231',round(c.sum()),'lost groups',round(c[~c.index.isin(n.index)].sum(),1),'zero weight',(P.W==0).sum()); x=P.x.to_numpy(),P.y.to_numpy(),P.z.to_numpy()
    d=np.sqrt(x[0]**2+x[1]**2+x[2]**2); EF={0:.006,1:.02,2:.05,3:.2,4:.05,5:.005,6:.001}; ef=np.where(P.reg<7,P.reg.map(EF).fillna(.001),.004*(300/np.maximum(d,300))**2*np.exp(-np.maximum(d-1500,0)/1500)); ef=np.where(P.Z==1,ef*.02,ef)
    y=np.load(C+SET[tg][2 if HL else 1]+'.npz'); e=y['p'].max(1); m=inwin(y['t']/1e6)&(y['kind']==1)&(e>2.5)&(e<8); hv=pd.Series(y['w'][m]).groupby(y['vol'][m]).sum()                # hard pulses per volume in ROOM1231, only to steer the sampling
    M_=(P.W*ef).groupby(P.vol).sum(); ef=ef*P.vol.map((hv.reindex(M_.index).fillna(0.)+.3*M_)/M_).to_numpy()
    ef=np.nan_to_num(ef); ef=np.where(P.Z.isin([1,13]),0,ef) if S=='F' else ef; ef=np.where((P.reg>=6)&P.Z.isin([11,14,17,19,20,26]),ef*4,ef) if seed>2 and S!='F' else ef;  q=P.W.to_numpy()*ef**.8; q=q/q.sum(); W5=P.W.to_numpy()*(~P.Z.isin([1,13]) if S=='F' else 1); q=.95*q+.05*W5/W5.sum(); i=r.choice(len(P),N,p=q); w=P.W.to_numpy()[i]/(N*q[i]); print('sum w',w.sum(),'region mix',np.bincount(P.reg.to_numpy()[i],minlength=8))
    Z=P.Z.to_numpy()[i]
    if S=='F':                                   # one photon, flat in 2.7-11 MeV, no Al, no H; from far points 80 % of the photons go into the cone that covers a sphere of 110 cm around the centre
        E=r.uniform(2.7,11.,N); X=np.c_[x[0][i],x[1][i],x[2][i]]; D=np.linalg.norm(X,axis=1); far=D>1300.; cm_=np.where(far,np.sqrt(1-np.clip(1100./np.maximum(D,1300.),0,1)**2),-1.); c=2*r.random(N)-1; f_=2*np.pi*r.random(N); inc=far&(r.random(N)<.8); c=np.where(inc,cm_+(1-cm_)*r.random(N),c); ax=-X/np.maximum(D,1e-6)[:,None]; h_=np.where(np.abs(ax[:,[1]])<.9,[[0.,1.,0.]],[[1.,0.,0.]]); u1=np.cross(ax,h_); u1/=np.linalg.norm(u1,axis=1)[:,None]; u2=np.cross(ax,u1); sn=np.sqrt(1-c*c); V=c[:,None]*ax+(sn*np.cos(f_))[:,None]*u1+(sn*np.sin(f_))[:,None]*u2
        pd_=np.where(far,.2/2+.8*(c>cm_)/(1-cm_),.5); w=w*.5/pd_; f=f'{T}run/src_{tg}_F_{seed}'; np.c_[X,P.t.to_numpy()[i],-np.ones(N),E,V].astype('<f4').tofile(f+'.bin'); np.savez(f+'.npz',w=w,Z=Z,reg=P.reg.to_numpy()[i],t=P.t.to_numpy()[i],pt=i,E=E,vol=P.vol.to_numpy()[i]); print('sum w after direction',w.sum()); print('F events',N,'photons',N); sys.exit()
    for s in S:
        ph=np.empty(N,object)
        for z in np.unique(Z):
            m=np.flatnonzero(Z==z); L=lists(s,int(z)) or lists('G',26); D=draw(L,len(m),r)
            for a,b in zip(m,D): ph[a]=b[b>.25]
        ok=np.array([len(b)>0 for b in ph]); k=np.flatnonzero(ok); f=f'{T}run/src_{tg}_{s}_{seed}'
        with open(f+'.bin','wb') as o:
            for a in k: j=i[a]; np.r_[x[0][j],x[1][j],x[2][j],P.t[j],len(ph[a]),ph[a]].astype('<f4').tofile(o)
        np.savez(f+'.npz',w=w[k],Z=Z[k],reg=P.reg.to_numpy()[i][k],t=P.t.to_numpy()[i][k],pt=i[k],vol=P.vol.to_numpy()[i][k],d=d[i][k]); print(s,'events',len(k),'photons',sum(len(ph[a]) for a in k),flush=True)
