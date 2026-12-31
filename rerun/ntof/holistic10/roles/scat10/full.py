"""walls and narrow-sample tracks in the second chamber: data against Geant4 per trigger whose line passes < 20 mm from the axis.
 usage full.py ; samples: own complete decays (full/, written only if two arms have a wall hit, so triggers come from the old ones), r2 (turned), u2 (as born); triggers per decay from complete decays (own + X). An event with two triggers counts half per order (data hold it once)."""
from trk_g4 import *
def slp(d,rng):
    x=d; a=x.arm.to_numpy(); P=x[['gx','gy','gz']].to_numpy(float); v=x[['px','py','pz']].to_numpy(float); e=x.ke.to_numpy(float); r=np.arange(len(x)); n=np.where(a>=2,2,0); l=2-n; s=np.sign(P[r,n]); q=v[r,n]*s; q=np.where(np.abs(q)<1e-3,1e-3,q); T=np.stack([v[r,l],v[:,1]],1)/np.abs(q)[:,None]; g=.08*(e+.511)/(e*(e+1.022)); E=np.zeros_like(T)
    for i in range(4): m=a==i; E[m]=S.err(T[m],Lt[i],rng,'cos',0.)
    Tm=T+E+rng.standard_t(5,size=T.shape)/1.12*g[:,None]*(1+T**2); DW=224.-np.abs(P[r,n]); M=P.copy(); M[r,l]+=T[:,0]*DW; M[:,1]+=T[:,1]*DW; M[r,n]=s*224.; D=np.zeros_like(P); D[r,n]=s; D[r,l]=Tm[:,0]; D[:,1]=Tm[:,1]; D/=np.linalg.norm(D,axis=1)[:,None]
    N=np.cross(D,AX); N/=np.linalg.norm(N,axis=1)[:,None]; aa=M-CAP; b=D@AX; ss=((aa@AX)*b-(aa*D).sum(1))/np.maximum(1-b*b,1e-6); dn=np.abs(M[r,n]-CAP[n]); y=M[:,1]-CAP[1]; cl=(M[r,l]-CAP[l]-AX[l]*y)/dn; ch=y/dn
    return dict(c=np.abs((aa*N).sum(1)),h=np.abs(aa[:,1]+ss*D[:,1]),ok=np.abs(Tm).max(1)<.5,R=np.maximum(np.abs(Tm[:,0]-cl),np.abs(Tm[:,1]-ch)),nar=(np.abs(cl)<.45)&(np.abs(ch)<.45))
def get(bases,seed=4):
    d,N=rd(bases); k=d.trk.to_numpy(); o=slp(d[k],np.random.default_rng(seed))
    for c,v in o.items(): d[c]=False if v.dtype==bool else np.nan; d.loc[k,c]=v
    d['eff']=0.
    for i in range(4): m=k&(d.arm==i).to_numpy(); d.loc[m,'eff']=rel1(d[m],Lt[i])*EFF[Lt[i]]
    return d,N
tt=pd.read_parquet('../../holistic9/refpair9/trig.parquet',columns=['arm','c']); NA={a:((tt.arm==a)&(tt.c<20)).sum() for a in 'ABCD'}; TD=pd.read_csv('trk_data.csv'); TD=TD[TD.trig=='<20'].set_index('arm2'); nw=pd.read_parquet('narrow.parquet')
def pairs(d):
    a=d[d.tr&d.ok&(d.c<20)][['id','arm','h']].rename(columns=dict(arm='a1',h='h1')); q=a.merge(d[d.wall][['id','arm','ok','eff','tr','ke','R','nar','track','gx','gy','gz']+[c for c in ('w_new',) if c in d]],on='id'); q=q[(q.a1!=q.arm)&~(q.a1+q.arm).isin([1,5])].copy(); q['L1'],q['L2']=Lt[q.a1],Lt[q.arm]; q['w']=np.where(q.tr,.5,1.); q['T']=q.ok&q.nar&(q.h1<60)&(q.R<9); return q
def table(q,N,ntr,lab,W=None):
    w=q.w.to_numpy()*(1 if W is None else W); w=w/N/q.L1.map(ntr).to_numpy(); wa=w*q.L1.map(NT20).to_numpy(); ta=w*q.L1.map(NA).to_numpy()*q.eff.to_numpy(); R=[]; er=lambda x,i:np.sqrt((pd.Series(x).groupby(i).sum()**2).sum()); L2=q.L2.to_numpy(); T=q['T'].to_numpy(); X=q.R.to_numpy(float); ids=q.id.to_numpy()
    for a in ('A','B','C','D','ACD'):
        k=np.isin(L2,list(a)); dw=TD.walls[list(a)].sum(); ew=np.sqrt((TD.ew[list(a)]**2).sum()); s=nw[nw.arm2.isin(list(a))]; o=dict(sample=lab,arm=a,wall_d=round(dw),wall_g=wa[k].sum(),wall_e=er(wa[k],ids[k]),wall_r=dw/wa[k].sum()); o['wall_er']=o['wall_r']*np.hypot(ew/dw,o['wall_e']/o['wall_g'])
        for nm,lo,hi in (('trk',0,9),('lt2',0,.2),('gt2',.2,9),('gt3',.3,9)):
            m=k&T&(X>=lo)&(X<hi); n=((s.R>=lo)&(s.R<hi)).sum(); g=ta[m].sum(); e=er(ta[m],ids[m]); o.update({nm+'_d':n,nm+'_g':g,nm+'_e':e,nm+'_r':n/g if g else np.nan,nm+'_er':n/g*np.hypot(n**-.5,e/g) if g else np.nan})
        R.append(o)
    return pd.DataFrame(R)
NT20={a:NT[(a,20)] for a in 'ABCD'}
if __name__=='__main__':
    fl=sorted(x[:-6] for x in glob.glob('full/f12_*_n.txt')); fx,Nx=get(X); O=[]; f,Nf=(get(fl) if fl else (None,0)); print('complete decays, old %.2e, own %.2e'%(Nx,Nf)); cnt=lambda d,a:((d.arm=='DBAC'.index(a))&d.tr&d.ok&(d.c<20)).sum()
    ntr={a:cnt(fx,a)/Nx for a in 'ABCD'}; print('triggers <20 mm per 1000 decays',{a:round(1e3*v,3) for a,v in ntr.items()})
    O.append(table(pairs(fx),Nx,ntr,'complete, old'))
    if fl: q=pairs(f); O.append(table(q,Nf,ntr,'complete, own')); q.to_parquet('full_pairs.parquet')
    for nm,p in (('two at capsule, turned','r2'),('two at capsule, as born','u2')): d,N=get(sorted(x[:-6] for x in glob.glob(N6+f'/sim/{p}_*_n.txt'))); O.append(table(pairs(d),N,ntr,nm))
    O=pd.concat(O); O.to_csv('full.csv',index=False); pd.set_option('display.width',250); print(O[['sample','arm']+[c for c in O if c[:4]=='wall']].round(2).to_string()); 
    for nm in ('trk','lt2','gt2','gt3'): print(O[['sample','arm']+[c for c in O if c[:4]==nm+'_']].round(2).to_string())
