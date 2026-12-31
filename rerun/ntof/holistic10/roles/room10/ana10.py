"""ana10.py [dir of prod files] -- every main number from the old room runs (raw and scaled as in rounds 7-9) and from ROOM1231, with one code. Per 7e12 protons; flux factors of ear2_beam.flux are inside ana.npulse. -> table10.csv, time10.csv, gas10.csv, el10.csv"""
import sys,os,glob,gzip,numpy as np,pandas as pd,uproot
from collections import defaultdict
H='/media/ucla/work/ntof_pass2/'; ME=H+'holistic10/room10/'; sys.path[:0]=[H+'holistic3/room',H+'holistic9/refsoft',H+'holistic2/escale']; import ana
from ntof_calorimetry import scint_cal as sc
PROD=sys.argv[1] if len(sys.argv)>1 else ME+'eos/prod/'; os.chdir(ME); FL=1.   # ana.npulse already holds the factors .96 / .98 of ear2_beam.flux (checked against the stored weights); .96 here would apply them twice
W_=pd.read_csv(H+'holistic3/xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W_.index: LU[z]=W_.loc[z].to_numpy()
# drift gas: kind 2, Z 18 = false (n,alpha) on 36Ar (G4NDL takes 37Ar; role flash10). Moved to kind -3 and subtracted from the total (kind -1); kind -2 (heavy particles) still contains it.
src=open(H+'holistic3/ref3/room2/build.py').read(); exec(src[src.index('REG=['):src.index("if __name__")])      # REG, region()
KH=dict(none=.84,B4C=.83,**{'3He':.97}); KN=dict(none=.81,B4C=.81,**{'3He':.96}); FIB=.86; PER=dict(none='none',B4C='pre',**{'3He':'pre'}); G='DBAC'
O3=H+'holistic3/room/'; o=lambda d:(O3+f'eos/{d}/',O3+f'condor/{d}.sub'); N=(PROD,ME+'condor/prod.sub')
SETS={('old','none'):(*o('nplate'),'npn_'),('old','B4C'):(*o('b4n'),'b4n_'),('old','3He'):(*o('nplate'),'nph_'),('old','E_none'):(*o('mains2'),'rn_no_ins_'),('old','E_nopb'):(*o('mains2'),'rn_no_nopb_'),('old','E_3He'):(*o('mains2'),'rn_he_ins_'),
      ('new','none'):(*N,'n_'),('new','B4C'):(*N,'b_'),('new','3He'):(*N,'h_'),('new','E_none'):(*N,'en_'),('new','E_nopb'):(*N,'ex_'),('new','E_3He'):(*N,'eh_')}
def jobs(sub):
    J={}
    for l in open(sub):
        f=l.split()
        if len(f) in(7,8) and f[1].isdigit(): J[f[0]]=dict(n=int(f[1]),lo=float(f[3]),hi=float(f[4]),opt=f[-1])
    return J
def load(v,s):
    d,sub,pre=SETS[v,s]; J={t:j for t,j in jobs(sub).items() if t.startswith(pre) and os.path.exists(d+t+'_clu.root')}
    if not J: return None
    c=ME+f'cache/{v}_{s}_{len(J)}.npz'; ct=c[:-4]+'_tal.parquet'; cg=c[:-4]+'_gas.parquet'; os.makedirs(ME+'cache',exist_ok=True)
    if not os.path.exists(c):
        n=defaultdict(int); O=defaultdict(list); T=[]; Gs=[]; C=[]
        for j in J.values(): n[j['lo']]+=j['n']
        for i,(t,j) in enumerate(J.items()):
            w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; f=uproot.open(d+t+'_clu.root'); a=f['clu'].arrays(['ev','p','g','arm','t','kind','Z','A','E0','vol','ntr','dca'],library='np'); m=(a['t']>9e5); q=pd.read_csv(d+t+'_tally.csv.gz')
            nm=q.drop_duplicates('vol').set_index('vol'); rg={x:REG.index(region(y,z)) for x,y,z in zip(nm.index,nm.name,nm.tag)}
            for k in a: O[k].append(a[k][m])
            O['reg'].append(np.array([rg.get(x,7) for x in a['vol'][m]],'i1')); O['w'].append(np.full(m.sum(),w)); O['lo'].append(np.full(m.sum(),j['lo'])); T.append(q.assign(nw=q.n*w,v=q.n*w*w,lo=j['lo'])); 
            if os.path.exists(d+t+'_gas.csv.gz'): g=pd.read_csv(d+t+'_gas.csv.gz'); Gs.append(g.assign(kw=g.keV*w,v=g.keV2*w*w,lo=j['lo']))
            if 'cap' in f: x=f['cap'].arrays(library='pd'); x['wt']=x.w*w; x['name']=x.vol.map(nm.name); C.append(x)
        np.savez(c,njobs=len(J),dec=len(n),**{k:np.concatenate(x) for k,x in O.items()}); T=pd.concat(T).groupby(['kind','name','tag','mat','Z','A','tb','lo'],dropna=False)[['nw','v']].sum().reset_index(); T.to_parquet(ct)
        if Gs: pd.concat(Gs).groupby(['arm','tb','kind','name','tag','Z','lo'],dropna=False)[['n','kw','v']].sum().reset_index().to_parquet(cg)
        if C: pd.concat(C).to_parquet(c[:-4]+'_cap.parquet')
    x=dict(np.load(c)); x['tal']=pd.read_parquet(ct); x['gas']=pd.read_parquet(cg) if os.path.exists(cg) else None; x['cap']=pd.read_parquet(c[:-4]+'_cap.parquet') if os.path.exists(c[:-4]+'_cap.parquet') else None; return x
WIN=(1.008,3.6,7,20.); AW=dict(A=29.,B=37.,C=40.,D=40.); PT=dict(A=120.,B=142.,C=160.,D=137.); six=('A1','A2','B2','C1','C2','D1')
def obs(x,per,corr=False,nr=8,seed=1):
    """value and variance of every counter observable"""
    r=np.random.default_rng(seed); w=x['w'].copy(); k=x['kind']; Z=x['Z']
    if corr:
        w*=np.where(Z==1,KH[per],KN[per])*(np.where(x['reg']==0,1.,FIB) if per=='3He' else 1.) if per else 1.
    p_=PER[per]; ms=x['t']/1e6+72.2985*19.5/np.sqrt(x['E0'])*1e-3*(19.66/19.5-1); ok=(k!=3)&(ms>1.008)&(ms<20.); D=defaultdict(lambda:np.zeros(2)); act=(k==3)&(x['A']==28)&np.isin(Z,(13,14))
    def add(n,q,m,wt): D[n]+=[(wt*m).sum()/nr,(wt*wt*m).sum()/nr]
    for a in range(4):
        A=G[a]; q=np.flatnonzero((x['arm']==a)&(ok|act)); g=x['g'][q].astype(float); p=x['p'][q].astype(float); o_,c_=ok[q],act[q]; t=ms[q]; h1=Z[q]==1; w0=w[q]
        for _ in range(nr):
            mv=np.stack([np.where(g[:,i]>1e-3,sc.smear_wall_mV(np.maximum(g[:,i],1e-3),f'{A}{i+1}',r),0) for i in range(4)],1); E_=mv/np.array([sc.W.k[f'{A}{i+1}'] for i in range(4)]); wall=mv.max(1)>AW[A]
            for i in range(4): add('Al28 walls',q,c_&(E_[:,i]>=.5)&(E_[:,i]<1.2),w0)
            for b in(0,1):
                n=f'{A}{b+1}'; e0=np.maximum(p[:,b],1e-3); m0=np.where(p[:,b]>1e-3,sc.smear_mV(e0,n,r,period=p_),0.); E=sc.plastic_MeV(m0,n,period=p_)[0]; E=np.where(p[:,b]>1e-3,E,0); wt=w0*np.where(k[q]==1,LU[Z[q],np.minimum((p[:,b]*2).astype(int),23)],1.)
                edge=sc.plastic_MeV(np.array([PT[A]]),n,period='prod')[0][0]; tr=E>edge; hd=o_&(E>3)&(E<7)
                mp=np.where(p[:,b]>1e-3,sc.smear_mV(e0,n,r,period='prod'),0.); Ep=np.where(p[:,b]>1e-3,sc.plastic_MeV(mp,n,period='prod')[0],0)
                add('Al28 plastics',q,c_&(Ep>=1)&(Ep<3),w0); add('soft 1-1.75',q,o_&(E>1)&(E<1.75),wt); add('hard 3-7',q,hd,wt); add('hard 3-7 not H',q,hd&~h1,wt); add('hard Al',q,hd&(Z[q]==13),wt)
                for lo,hi in zip(WIN[:-1],WIN[1:]): add(f'hard {lo:.0f}-{hi:.0f} ms',q,hd&(t>=lo)&(t<hi),wt); add(f'soft {lo:.0f}-{hi:.0f} ms',q,o_&(E>1)&(E<1.75)&(t>=lo)&(t<hi),wt)
                if n in six: s3=o_&(E>3)&(E<8); add('_s3',q,s3,wt); add('_p3',q,s3&wall,wt); add('triggers, 6 bars',q,o_&tr&wall,wt); add('_trk',q,o_&tr&wall&(x['ntr'][q]>0),wt)
                if A in 'AC':
                    k_=(k[q]!=3)&tr&wall&(x['ntr'][q]>0)&(np.abs(x['dca'][q])<20)
                    for lo,hi in((3,16),(12,25)): add(f'tracks from the capsule A,C {lo}-{hi} ms',q,k_&(t>=lo)&(t<hi),wt)
    D['wall share P']=np.array([D['_p3'][0]/D['_s3'][0],D['_p3'][1]/D['_s3'][0]**2]); D['track share of triggers']=np.array([D['_trk'][0]/D['triggers, 6 bars'][0],D['_trk'][1]/D['triggers, 6 bars'][0]**2]); return dict(D)
TBE=lambda b:1e-3*10**((b-1)/8)      # lower edge of tally bin b [ms]
def fr(b,a,c):                       # share of the bin (log-uniform) inside a..c ms
    l=np.log(TBE(b)); return np.clip((np.minimum(np.log(c),l+np.log(10)/8)-np.maximum(np.log(a),l))/(np.log(10)/8),0,1)
def tallies(x,s):
    t=x['tal']; k=t[(t.kind==1)|(t.kind==2)]; f=fr(k.tb.to_numpy(),1.008,20.); o={}; q=lambda m:np.array([(k.nw*f)[m].sum(),(k.v*f)[m].sum()])
    cap=k.kind==1; o['captures H, 1-20 ms']=q(cap&(k.Z==1)); o['captures Al outside the capsule, 1-20 ms']=q(cap&(k.Z==13)&(k.name!='He3Cap_Al')); o['captures Si,Fe,Cu, 1-20 ms']=q(cap&k.Z.isin([14,26,29]))
    o['captures in the set-up, not H, 1-20 ms']=q(cap&(k.Z!=1)&(k.tag=='setup'))
    if s=='3He':
        g=fr(k.tb.to_numpy(),3,16); m=cap&(k.name=='He3Cap_Al')&(k.Z==13); o['captures Al in the capsule, 3-16 ms']=np.array([(k.nw*g)[m].sum(),(k.v*g)[m].sum()]); g=fr(k.tb.to_numpy(),8,76); m=(k.kind==2)&(k.name=='He3Gas'); o['3He(n,p) 8-76 ms']=np.array([(k.nw*g)[m].sum(),(k.v*g)[m].sum()]); E=lambda a:.5*1.674927e-27*(19.5/(a*1e-3))**2/1.602177e-19; n=ana.npulse(E(76),E(8)); o['3He share of the beam, 8-76 ms']=np.array([o['3He(n,p) 8-76 ms'][0]/n,o['3He(n,p) 8-76 ms'][1]/n/n])/np.array([FL,FL**2])
    return o
if __name__=='__main__':
    R=[]; Gs=[]
    for (v,s) in SETS:
        x=load(v,s)
        if x is None: print(v,s,'no files'); continue
        per={'E_none':'none','E_nopb':'none','E_3He':'3He'}.get(s,s); print(v,s,'jobs',int(x['njobs']),'decades',int(x['dec']),'clusters',len(x['w']),flush=True)
        for lab,c in((v+' raw',False),)+((('old scaled',True),) if v=='old' and s in PER else ()):
            D=obs(x,per,c); 
            if not c: D|=tallies(x,per)
            for k,(a,b) in D.items():
                if k[0]!='_': q=1. if k.split()[0] in('wall','track') else FL; R.append(dict(set=s,version=lab,quantity=k,value=a*q,err=b**.5*q))
        if x['gas'] is not None: g=x['gas']; Gs.append(g.assign(set=s))
    R=pd.DataFrame(R); R.to_csv('table10.csv',index=False)
    if Gs: g=pd.concat(Gs); F_=(g.kind==2)&(g.Z==18); X=g[F_]; g=pd.concat([g[~F_],X.assign(kind=-3),X.assign(kind=-1,kw=-X.kw,v=0.)]); g['t_lo_ms']=np.where(g.tb>0,TBE(g.tb),0.); g=g.groupby(['set','arm','tb','t_lo_ms','kind','tag','Z'],dropna=False)[['kw','v']].sum().reset_index(); g['keV_per_pulse']=g.kw*FL; g['err']=g.v**.5*FL; g.drop(columns=['kw','v']).to_csv('gas10.csv',index=False)
    p=R.pivot_table(index=['set','quantity'],columns='version',values=['value','err'],sort=False); pd.set_option('display.width',220); pd.set_option('display.max_rows',300); print(p.round(4).to_string())
