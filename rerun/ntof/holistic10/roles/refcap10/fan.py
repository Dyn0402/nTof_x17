"""fan.py <3he|none> -- hard pulses (3-7 MeV) of the flat-photon runs weighted with M (own reading of CapGam) and G (list of 11.4.3): closure against raw ROOM1231, factors M/G per element, place and source energy; factors of gamma10 applied to the same clusters; total. -> fan_<tg>.csv"""
import sys,glob,os,json,re,numpy as np,pandas as pd,uproot
from ntof_calorimetry import scint_cal as sc
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/'; H='/media/ucla/work/ntof_pass2/holistic3/xs/cap/'; ed=np.arange(0,12.01,.01); PER={'3he':'pre','none':'none'}
sys.path.insert(0,H); from spectra import ISO,SY
def Gs(z):
    e=[];n=0
    for l in open(f'{H}spectra_g4/o114/z{z}.csv'):
        x=l.split(',')
        if l[0]=='A' or len(x)<4: continue
        n+=1; e.append(np.array(x[4:],float)/1e3)
    e=np.concatenate(e); return np.histogram(e,ed,weights=np.full(len(e),1/n))[0]
def Ms(z):
    if z==82: return None
    W=0;h=0
    for a,ab,s,q in ISO[z]:
        f=glob.glob(f'{H}dl/g_{a}{SY[z]}__*.json')
        if not f: continue
        L=[(float(g['energy']['value'])/1e3,float(g['absoluteIntensity']['value'])/100) for g in json.load(open(f[0]))['gammaRecords'] if g['energy'].get('value') is not None and g.get('absoluteIntensity',{}).get('value') is not None]
        if not L: continue
        L=np.array(L); W+=ab*s; h=h+ab*s*np.histogram(L[:,0],ed,weights=L[:,1])[0]
    return h/W if W else None
S={}
def spec(s,z,E):
    if (s,z) not in S:
        h=None
        if os.path.exists(f'{H}spectra_g4/o114/z{z}.csv'): h=Gs(z) if s=='G' or z==13 else Ms(z) if z in ISO else None; h=Gs(z) if h is None else h
        elif z in ISO: h=Ms(z)
        else: h=Gs(26)
        S[s,z]=np.r_[0,np.cumsum(h)]
    c=S[s,z]; return (np.interp(E+.15,ed,c)-np.interp(E-.15,ed,c))/.3
def hard(p0,p1,arm,per,r,nr):
    o=[]
    for a in range(4):
        for b,p in((0,p0),(1,p1)):
            k=np.flatnonzero((arm==a)&(p>1.5)); e=p[k].astype(float); n='DBAC'[a]+str(b+1)
            for _ in range(nr): E=sc.plastic_MeV(sc.smear_mV(e,n,r,period=per),n,period=per)[0]; o.append(k[(E>3)&(E<7)])
    return np.concatenate(o)
def frame(tg,nr=6):
    F=[f for f in sorted(glob.glob(B+f'f_{tg}_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; O=[]; r=np.random.default_rng(1)
    for f in F:
        sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(['ev','p','arm'],library='np'); q=np.load(B+f'src_{tg}_{sd}.npz'); k=hard(x['p'][:,0],x['p'][:,1],x['arm'],PER[tg],r,nr); e=x['ev'][k]; O.append(pd.DataFrame(dict(w=q['w'][e]*8.3/nr/len(F),E=q['E'][e],Z=q['Z'][e],reg=q['reg'][e],lo=q['lo'][e],pt=q['pt'][e]+(int(sd)>3)*10**7,id=e+int(sd)*10**7)))
    d=pd.concat(O,ignore_index=True)
    for s in 'GM':
        d[s]=0.
        for z,i in d.groupby('Z').groups.items(): d.loc[i,s]=d.w[i].to_numpy()*spec(s,int(z),d.E[i].to_numpy())
    return d,len(F)
def boot(d,by,nb=60):
    r=np.random.default_rng(0); u,j=np.unique(d.pt,return_inverse=True); O=[]
    for b in range(nb+1): c=np.ones(len(d)) if b==0 else np.bincount(r.integers(0,len(u),len(u)),minlength=len(u))[j]; O.append(d[['G','M']].mul(c,axis=0).groupby([d[x] for x in by]).sum())
    return O
PL=lambda r:np.where(r<=5,'set-up',np.where(r==6,'floor','hall'))
if __name__=='__main__':
    tg=sys.argv[1]; d,n=frame(tg); d['fast']=d.lo>1; d['pl']=PL(d.reg); print(tg,'runs',n,'hard pulses',d.id.nunique())
    R=pd.read_parquet(B+f'room_{tg}.parquet'); r=np.random.default_rng(2); k=hard(R.p0.to_numpy(),R.p1.to_numpy(),R.arm.to_numpy(),PER[tg],r,6); R=R.iloc[k].assign(id=k); R['w']/=6; R['fast']=R.lo>1; R['pl']=PL(R.reg); print('ROOM1231 raw, own count',R.w.sum())
    er=lambda q,c,i:np.sqrt((q.groupby(i)[c].sum()**2).sum())
    for nm,a,b in [('all but H, Al',(d.Z!=13),(~R.Z.isin([1,13]))),('Al',d.Z==13,R.Z==13)]:
        for f in(None,False,True):
            x=d[a&((d.fast==f) if f is not None else True)]; y=R[b&((R.fast==f) if f is not None else True)]; print(f'closure {nm:14s} fast {f}: own points x 11.4 list {x.G.sum():.1f} +- {er(x,"G","pt"):.1f}  ROOM {y.w.sum():.1f} +- {er(y,"w","id"):.1f}   | measured {x.M.sum():.1f}')
            if nm[0]=='a':
                for p in('set-up','floor','hall'): xx,yy=x[x.pl==p],y[y.pl==p]; print(f'      {p}: {xx.G.sum():.1f} +- {er(xx,"G","pt"):.1f}  {yy.w.sum():.1f} +- {er(yy,"w","id"):.1f}')
    o=d[d.Z!=13]; BB=boot(o,['pl','Z']); F=BB[0].M/BB[0].G; eF=np.std([(b.M/b.G).reindex(F.index) for b in BB[1:]],0); BF=boot(o,['pl','Z','fast']); FF=(BF[0].M/BF[0].G).unstack(); eFF=pd.Series(np.nanstd([(b.M/b.G).reindex(BF[0].index) for b in BF[1:]],0),index=BF[0].index).unstack()
    g=pd.read_csv('../gamma10/factors.csv').set_index(['place','Z']); T=pd.DataFrame(dict(mine=F,err=eF,slow=FF[False],e_slow=eFF[False],fast=FF[True],e_fast=eFF[True],G=BB[0].G)); T['gamma10']=g.factor.reindex(T.index); T['e_g10']=g.err.reindex(T.index); T.to_csv(f'fan_{tg}.csv'); print(T[T.G>.3].sort_values('G',ascending=False).round(2).to_string())
    # totals: raw ROOM clusters x factor. slow / fast factors shrunk to the pooled one per element when few pulses
    q=R[~R.Z.isin([1,13])]; al=R.w[R.Z.isin([1,13])].sum(); cnt=o.groupby(['pl','Z','fast']).id.nunique(); eF_={}
    def total(kind,b=0):
        f1=(BB[b].M/BB[b].G); f2=(BF[b].M/BF[b].G); fz=BB[b].groupby('Z').sum(); fz=fz.M/fz.G; s=0
        for (p,z,f),w in q.groupby(['pl','Z','fast']).w.sum().items():
            v=f2.get((p,z,f),np.nan) if kind=='split' and cnt.get((p,z,f),0)>=30 else f1.get((p,z),np.nan) if kind!='g10' else g.factor.get((p,z),np.nan)
            if kind=='slow': v=f2.get((p,z,False),np.nan) if cnt.get((p,z,False),0)>=30 else f1.get((p,z),np.nan)
            s+=w*(v if np.isfinite(v) else fz.get(z,1.) if np.isfinite(fz.get(z,1.)) else 1.)
        return al+s
    for kd in('g10','pooled','slow','split'): print('total beam part',kd,'%.1f'%total(kd),'' if kd=='g10' else '+- %.1f'%np.std([total(kd,b) for b in range(1,61)]),' raw %.1f'%R.w.sum())
