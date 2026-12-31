"""flat: measured / Geant4 spectra on the same photon histories. Every hard pulse of a flat single-photon run is weighted with spectrum(E)/flat. Per element and region group; then ROOM1231 raw counts x ratio."""
import sys,json; from ana import *; from refs import *; import src
from cl0 import room
FL=1./(11.-2.7); W2={}
def spec(s,z):
    if (s,z) not in W2:
        L=src.lists(s,int(z)) or src.lists('G',26); h=hist(np.concatenate(L[1]),np.full(sum(map(len,L[1])),1/len(L[1]))) if L[0]=='list' else hist(L[1],L[2])
        c=np.r_[0,np.cumsum(h)]; e=np.arange(0,12.001,.01); W2[s,z]=lambda E,c=c,e=e:(np.interp(E+.125,e,c)-np.interp(E-.125,e,c))/.25
    return W2[s,z]
MODES='GOMEN'
def frame(tg,halo=False):
    O=[]; r=np.random.default_rng(5); fs=[f for f in sorted(glob.glob(R+f'b_{tg}_F_*_clu.root')) if (int(f.split('_')[-2])>=50)==halo and 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; per=PER[tg]
    for i,f in enumerate(fs):
        x=uproot.open(f)['clu'].arrays(['ev','p','arm'],library='np'); q=dict(np.load(R+f'src_{tg}_F_{f.split("_")[-2]}.npz'))
        for a in range(4):
            for b in(0,1):
                k=np.flatnonzero((x['arm']==a)&(x['p'][:,b]>.5)); e=x['p'][k,b].astype(float); nm=G[a]+str(b+1)
                for _ in range(NR):
                    E=sc.plastic_MeV(sc.smear_mV(e,nm,r,period=per),nm,period=per)[0]; m=(E>3)&(E<7); ev=x['ev'][k][m]; ed=np.minimum((e[m]*2).astype(int),23); O.append(pd.DataFrame(dict(w=q['w'][ev]/len(fs)/NR/FL,Z=q['Z'][ev],reg=q['reg'][ev],pt=q['pt'][ev],Eg=q['E'][ev],l2=LT['O'][q['Z'][ev],ed],l3=LT['G'][q['Z'][ev],ed])))
    d=pd.concat(O).reset_index(drop=True)
    for s in MODES:
        d[s]=0.
        for z,i in d.groupby('Z').groups.items(): d.loc[i,s]=d.w[i]*spec(s,z)(d.Eg[i].to_numpy())
    d['Gt']=d.G*d.l3; d['Ot']=d.O*d.l2; return d
C8=list('GOMEN')+['Gt','Ot']
def boot(d,by,nb=60):
    """sums per group and bootstrap over capture points"""
    u,j=np.unique(d.pt,return_inverse=True); r=np.random.default_rng(0); B=[d.groupby(by)[C8].sum()]
    for _ in range(nb): c=np.bincount(r.integers(0,len(u),len(u)),minlength=len(u))[j]; B.append(d[C8].mul(c,axis=0).groupby(d[by]).sum().reindex(B[0].index).fillna(0.))
    return B
if __name__=='__main__':
    out={}
    for tg in('3he','none','b4c'):
        if not [f for f in glob.glob(R+f'b_{tg}_F_*_clu.root') if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]: continue
        d=frame(tg); B=boot(d,'Z'); t=B[0]; rr=lambda b,s:b[s]/b.G; T=pd.DataFrame({s:rr(t,s) for s in C8[1:]}); T['err M/G']=np.std([rr(b,'M').to_numpy() for b in B[1:]],0); T.insert(0,'G',t.G); A=room(src.SET[tg][1],PER[tg]); T.insert(0,'ROOM',A.groupby('Z').w.sum()); print(tg,len(d)//NR,'pulses'); print(T.sort_values('ROOM',ascending=False).head(18).round(2).to_string())
        for nm,ss in(('beam',src.SET[tg][1]),('halo',src.SET[tg][2])):
            A=room(ss,PER[tg]); a=A.groupby('Z').w.sum(); al=a.reindex([1,13]).fillna(0).sum(); o=a.drop([1,13],errors='ignore'); tot={s:al+sum(v*(t[s]/t.G).replace([np.inf,np.nan],1.).get(z,1.) for z,v in o.items()) for s in C8}; e=np.std([al+sum(v*(b.M/b.G).replace([np.inf,np.nan],1.).get(z,1.) for z,v in o.items()) for b in B[1:]]); print('  ',tg,nm,'raw %.1f Al+H %.1f'%(a.sum(),al),{k:round(v,1) for k,v in tot.items()},'err M %.1f'%e); out[f'{tg} {nm}']=dict(tot,raw=a.sum(),alh=al,eM=e)
    json.dump(out,open('flat.json','w'),indent=1)
