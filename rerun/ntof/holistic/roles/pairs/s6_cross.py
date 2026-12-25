"""s6_cross.py -- Geant4 pairs in two different chambers per tracked arm-event: 12B capsule, 12B scintillators (own runs), captures (library); all, and with the signal cuts (capsule axis as drawn, true directions smeared by 25 mrad)."""
from s4_src import *; from cross_tab import lines; from pathlib import Path; from sept26_prelim_analysis import same_chamber_g4 as G; N={0:'D',1:'B',2:'A',3:'C'}; rng=np.random.default_rng(2)
def ana(lab,Q,w=.285,p=3.2):
    q=prep(Q); q=q[q.ins]; q['f']=(q.wall_bar_eV>=w*1e6)&(q.plas_bar_eV>=p*1e6); q['trig']=q.groupby('ev').f.transform('any'); q=q[q.trig]; tr=q.groupby('arm').ev.nunique(); q=q.sort_values('f',ascending=False).drop_duplicates(['ev','arm']); O=[]
    for a,c in ((2,3),(2,0),(3,0),(2,1),(3,1)):
        j=q[q.arm==a].merge(q[q.arm==c],on='ev',suffixes=('1','2')); n=len(j); nt=tr.get(a,0)+tr.get(c,0)
        if n:
            P=lambda s:j[[f'g{x}0{s}' for x in 'xyz']].to_numpy(float)
            def D(s): d=j[[f'p{x}0{s}' for x in 'xyz']].to_numpy(float); d=d/np.linalg.norm(d,axis=1)[:,None]; d+=rng.normal(size=d.shape)*.025; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((P(s)*d).sum(1))[:,None]
            doca,V,b=lines(P(1),D(1),P(2),D(2)); op=np.degrees(np.arccos(np.clip(b,-1,1))); s=(doca<20)&(np.hypot(V[:,0],V[:,2])<20)&(abs(V[:,1])<45); ns,n9=s.sum(),(s&(op>109)).sum()
        else: ns=n9=0
        O.append(dict(sample=lab,pair=N[a]+N[c],tracked=nt,pairs=n,per1e5=1e5*n/nt,err=1e5*max(n,1)**.5/nt,signal=ns,sig_per1e5=1e5*ns/nt,sig_err=1e5*max(ns,1)**.5/nt,gt109=n9))
    return O
O=[]; F=sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet')); O+=ana('12B capsule',pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in F]))
O+=ana('12B plastic A,C',rd('g4/pl[1-9]*.parquet').pipe(lambda d:d)); L,_=G.load(Path('/media/ucla/work/ntof_pass2/g4lib2/parts_lib')); e=L.cap.astype(str).str.contains('elsewhere'); O+=ana('captures capsule',L[~e]); O+=ana('captures elsewhere',L[e]); O=pd.DataFrame(O); print(O.round(2).to_string()); O.to_csv('g4_cross.csv',index=False)
