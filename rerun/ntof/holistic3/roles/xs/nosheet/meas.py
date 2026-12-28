"""meas.py -- 12B decays in the capsule per 7e12 protons for every capsule shape, with (new/sim) and without (nosheet/sim) the rear Al sheets.
Offline triggers at the hardware edges and at 3.3, 4, 5, 6 MeV (wall x 1.15 there), and triggers with a chamber track (A, C, D). Energy scale: escale's tables (old) or the refit without the sheet (new). 12B from outside: classes from my runs, weights 'fit' = far-track fit, 'field' = even carbon field; total normalised to SHARE of all hardware-edge triggers. -> meas.csv, meas_mean.csv
usage: meas.py <share> [geometry ns|ws] [scale old|new]"""
import sys,os,glob,json,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
SHARE=float(sys.argv[1]); GEO=sys.argv[2]; SC=sys.argv[3]; HERE='/media/ucla/work/ntof_pass2/holistic3/xs/'; YD='/media/ucla/work/ntof_pass2/holistic2/yield/'; ARM='ABCD'; G4={'D':0,'B':1,'A':2,'C':3}; CUT=('hw',3.3,4.,5.,6.)
if SC=='new': S.P=pd.read_csv(HERE+'nosheet/escale/tables/plastic.csv').set_index('bar')
W0={'fit':None,'field':dict(plastic=9062.,liquid=19611.,lsvessel=7499.,wall=2266.,chamber=616.)}
def lim(arm,ec): return np.array([S.edge(f'{arm}{b}') if ec=='hw' else max(float(S.plastic_mV(ec,f'{arm}{b}')),S.edge(f'{arm}{b}')) for b in(1,2)]),np.array([S.edge(f'W{arm}{g}') for g in(1,2,3,4)])*(1. if ec=='hw' else 1.15)
def data():
    D=pd.read_parquet(YD+'cache40.parquet'); C=pd.read_parquet(YD+'cos.parquet'); X=json.load(open(YD+'expo.json')); q=0.
    for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/scint/cand2/*.parquet')): z=pd.read_parquet(f,columns=['bunch','ppp']); q+=z.groupby('bunch').ppp.first().sum()*1e10/7e12
    fo=X['bunches']*34/X['cos_live_ms']; TF=np.exp(-40/29.14)-np.exp(-74/29.14); o={}
    for i,a in enumerate(ARM):
        d,c=D[D.arm==i],C[C.arm==i]
        for ec in CUT: p,w=lim(a,ec); n=lambda t:((t[['p1','p2']].to_numpy()>=p).any(1)&(t[['s0','s1','s2','s3']].to_numpy()>=w).any(1)).sum(); o[a,ec]=(n(d)-n(c)*fo)/q/TF
    return o
def sim(pat,d):
    n=0;A=[]
    for j,f in enumerate(sorted(glob.glob(d+pat+'_[0-9]_n.txt'))):
        s=f[:-6]; n+=int(open(f).read()); a=pd.read_parquet(s+'_arms.parquet',columns=['event','arm','g0','g1','g2','g3','pL','pR'])
        if os.path.exists(s+'_tracks.parquet'):
            t=pd.read_parquet(s+'_tracks.parquet',columns=['event','arm','full','gx','gy','gz','px','py','pz']); t=t[t.full]; r=np.where(t.arm<2,t.px,t.pz); u=np.where(t.arm<2,t.pz,t.px)/r; v=t.py/r; t=t[(abs(u)<.5)&(abs(v)<.5)]; a=a.merge(t.drop_duplicates(['event','arm'])[['event','arm']].assign(trk=1),on=['event','arm'],how='left')
        else: a['trk']=0
        a['trk']=a.trk.fillna(0); A.append(a)
    if not n: return None
    A=pd.concat(A); o={}
    for a in ARM:
        x=A[A.arm==G4[a]]; r=np.random.default_rng(3); K=6; P=np.concatenate([np.stack([S.smear_mV(x[k].to_numpy(float),f'{a}{i+1}',r) for i,k in enumerate(('pL','pR'))],1) for _ in range(K)]); W=np.concatenate([np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{a}{i+1}',r) for i in range(4)],1) for _ in range(K)]); tr=np.tile(x.trk,K)>0
        for ec in CUT: p,w=lim(a,ec); h=(P>=p).any(1)&(W>=w).any(1); o[a,ec]=h.sum()/K/n; o[a,ec,'t']=(h&tr).sum()/K/n; o[a,ec,'e']=(h.sum()/K)**.5/n
    return o
if __name__=='__main__':
    D=data(); SD=HERE+('nosheet/sim/' if GEO=='ns' else 'new/sim/'); CL={k:sim(k,HERE+'nosheet/sim/') for k in('plastic','wall','chamber','liquid','lsvessel')}; CL={k:v for k,v in CL.items() if v}; CS={k:sim(k,SD) for k in('drawn','A2','B2','pubd','meas')}; CS={k:v for k,v in CS.items() if v}
    if GEO=='ws':                                      # classes with the sheet: geant's tables
        CD=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/tables/classes.csv').set_index('cls').decays
        for k in CL:
            t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/holistic2/geant/tables/arms_{k}.parquet')
            for a in ARM:
                x=t[t.arm==G4[a]]; r=np.random.default_rng(3); P=np.stack([S.smear_mV(x[c].to_numpy(float),f'{a}{i+1}',r) for i,c in enumerate(('pL','pR'))],1); W=np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{a}{i+1}',r) for i in range(4)],1)
                for ec in CUT: p,w=lim(a,ec); CL[k][a,ec]=((P>=p).any(1)&(W>=w).any(1)).sum()/CD[k]
    ft=pd.read_csv(HERE+('nosheet/far/fit_ns.csv' if GEO=='ns' and os.path.exists(HERE+'nosheet/far/fit_ns.csv') else 'nosheet/far/fit_ws.csv')).set_index('src').decays; W0['fit']={k:ft.get(k,0.) for k in CL}; TF=pd.read_csv(HERE+'nosheet/far/trk_frac.csv'); TF=TF[TF.ms=='40-74']; tfr={a:(g.tracks.sum()/g.own.sum()) for a,g in TF.groupby('arm')}; EFF=dict(A=.904,C=.834); R=[]
    for wn,w in W0.items():
        q={(a,ec):sum(w[k]*CL[k][a,ec] for k in CL) for a in ARM for ec in CUT}; qt={a:sum(w[k]*CL[k][a,'hw','t'] for k in CL) for a in ARM} if GEO=='ns' else None; f=SHARE*sum(D[a,'hw'] for a in ARM)/sum(q[a,'hw'] for a in ARM)
        for c,s in CS.items():
            for a in ARM:
                for ec in CUT: R.append(dict(w=wn,case=c,arm=a,cut=str(ec),rate=D[a,ec],out=f*q[a,ec],acc1000=1e3*s[a,ec],err=1e3*s[a,ec,'e'],decays=(D[a,ec]-f*q[a,ec])/s[a,ec]))
                if a in EFF and qt and s[a,'hw','t']>0: R.append(dict(w=wn,case=c,arm=a,cut='track',rate=D[a,'hw']*tfr[a],out=EFF[a]*f*qt[a],acc1000=1e3*EFF[a]*s[a,'hw','t'],err=0,decays=(D[a,'hw']*tfr[a]/EFF[a]-f*qt[a])/s[a,'hw','t']))
    R=pd.DataFrame(R); tag=f'{GEO}_{SC}_{SHARE:g}'; R.to_csv(f'meas_{tag}.csv',index=False); m=R.groupby(['w','case','cut'],sort=False).agg(rate=('rate','sum'),out=('out','sum'),acc=('acc1000','mean'),decays=('decays','mean'),rms=('decays',lambda x:100*x.std()/x.mean())).reset_index(); m['rel_hw']=m.decays/m.groupby(['w','case']).decays.transform('first'); m.to_csv(f'meas_mean_{tag}.csv',index=False)
    for v in('decays','acc'): print(v,tag); print(m.pivot(index=['w','case'],columns='cut',values=v)[[str(c) for c in CUT]+(['track'] if 'track' in set(m.cut) else [])].round(1).to_string())
    x=R[(R.case=='drawn')]; print('drawn, decays by arm'); print(x.pivot(index=['w','cut'],columns='arm',values='decays').round(0).to_string()); print('outside share by arm, hw'); y=x[x.cut=='hw']; print((y.out/y.rate).groupby([y.w,y.arm]).first().unstack().round(3).to_string())
