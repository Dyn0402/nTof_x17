"""lmap.py [q6|r] -- light maps of all eight bars from late single tracks (lt.parquet) against the posed 12B simulation, cell by cell (25 x 50 mm): the scale that gives the simulated deposits (scint_cal curve, trigger edges) the measured median above 1.12 x edge.
Simulated position = energy-weighted deposit position, blurred by the track's pointing error (27 mm). Even runs -> maps; odd runs -> test. -> lmap_<sel>.csv, lmap_summary.csv
Cell coordinates are local to the plastic plane (u < 0 = bar 1)."""
from ll import *; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ntof_calorimetry import scint_cal as S
SAMP=sys.argv[1] if len(sys.argv)>1 else 'r'; B2='/media/dylan/data/x17/holistic2/'; F=dict(q6=[B2+f'yield/sim/c{i}' for i in(1,2,3,4)],r=[B2+f'escale/sim/r{i}' for i in(1,2,3,4)])[SAMP]; inv_s={v:k for k,v in SIM.items()}
sm=np.concatenate([(lambda a:a[:len(a)//29*29].reshape(-1,29))(np.fromfile(f+'_light.f32','f4')) for f in F if os.path.exists(f+'_n.txt')])
G=dict(A=(185.62,-16.35),B=(183.62,-15.75),C=(183.62,-17.3),D=(187.62,-15.5)); CAL=dict(A=(-.048,.886,1.031,6.1),B=(-.12,.85,.98,7.),C=(-.174,.885,1.072,8.92),D=(-.139,.785,.840,7.45)); CU=dict(A=(-9.3,-31.3),B=(-3.45,-31.3),C=(9.3,-31.3),D=(3.45,-31.3)); W=dict(A=239.6,B=239.1,C=239.6,D=239.1)
UB=np.arange(-250,250.1,25); VB=np.arange(-150,150.1,50); T=pd.read_parquet(B2+'escale/lt.parquet'); T['arm']=T.arm.astype(str)
def cross(t,a):
    """crossing of the plastic plane; signs of the stored tangents are fixed by the pointing to the capsule"""
    L,uc=G[a]; al,lam,lv,off=CAL[a]; sx=np.sign(np.corrcoef(t.u,t.tanx.clip(-1,1))[0,1]); sy=np.sign(np.corrcoef(t.y_local,t.tany.clip(-1,1))[0,1]); ax=(t.u-CU[a][0])/W[a]; return (t.u+L*(al*ax+lam*sx*t.tanx)-off-uc).to_numpy(),(t.y_local+L*lv*sy*t.tany).to_numpy(),(sx,sy)
def cells(u,v): iu=np.digitize(u,UB)-1; iv=np.digitize(v,VB)-1; return np.where((iu>=0)&(iu<20)&(iv>=0)&(iv<6),iu*10+iv,-1)
SG=np.linspace(.6,1.5,181)
def scale(md,s,cut):
    """scale f with median(f s | f s > cut) = md"""
    s=np.sort(s); n=len(s); i=np.searchsorted(s,cut/SG); med=np.array([f*s[min((j+n)//2,n-1)] if j<n-4 else np.nan for f,j in zip(SG,i)]); med=np.maximum.accumulate(np.nan_to_num(med,nan=0)); return np.interp(md,med,SG)
if __name__=='__main__':
    R=[]
    for a in ARM:
        t=T[T.arm==a]; u,v,sg=cross(t,a); c=cells(u,v); r=t.run.to_numpy(); q=sm[sm[:,1]==inv_s[ARM.index(a)]]; rng=np.random.default_rng(3); K=6; ps=np.concatenate([np.stack([S.smear_mV(q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((3,10))],1) for _ in range(K)]); ws=np.concatenate([np.stack([S.smear_wall_mV(q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1) for _ in range(K)]); wo=(ws>[S.edge(f'W{a}{g}') for g in(1,2,3,4)]).any(1)
        print(a,len(t),'signs',sg,'mean u,v data',u.mean().round(1),v.mean().round(1))
        for b in(0,1):
            n=f'{a}{b+1}'; cut=1.12*S.edge(n); i=(3,10)[b]; Q=np.tile(q,(K,1)); su=Q[:,i+3]/np.maximum(Q[:,i],1e-3)+rng.normal(size=len(Q))*27; sv=Q[:,i+4]/np.maximum(Q[:,i],1e-3)+rng.normal(size=len(Q))*27; ko=wo&(ps[:,b]>cut*.55)&(ps[:,b]>ps[:,1-b]*S.edge(n)/S.edge(f'{a}{2-b}')); sc=cells(su,sv); amp=t[f'p{b+1}'].to_numpy(); lead=amp/S.edge(n)>t[f'p{2-b}'].to_numpy()/S.edge(f'{a}{2-b}'); kd=lead&(amp>cut)
            if b==0: print('  sim mean u,v',np.nanmean(su[ko]).round(1),np.nanmean(sv[ko]).round(1))
            for sel,ks in(('even',r%2==0),('odd',r%2==1),('all',r>0)):
                f0=scale(np.median(amp[kd&ks]),ps[ko,b],cut)
                for ce in np.unique(c[kd&ks&(c>=0)]):
                    x=amp[kd&ks&(c==ce)]; y=ps[ko&(sc==ce),b]
                    if len(x)<150 or (y>cut).sum()<250: continue
                    f=scale(np.median(x),y,cut); xl=x[x<np.quantile(x,.9)]; se=lambda z:1.25*z.std()/np.sqrt(len(z)); e=np.hypot(se(x),se(y[y>cut])/np.sqrt(1./K)*1.)/np.median(x)*1.6; R.append(dict(bar=n,sel=sel,u=UB[ce//10]+12.5,v=VB[ce%10]+25,R=f/f0,err=e,n=len(x),nsim=int((y>cut).sum()/K),bar_scale=f0))
    R=pd.DataFrame(R)
    for s in('even','odd','all'): R[R.sel==s].to_csv(H+f'lmap_{SAMP}_{s}.csv',index=False)
    O=[]
    for n,x in R.groupby('bar'):
        e,o,al=[x[x.sel==s].set_index(['u','v']) for s in('even','odd','all')]; j=e.join(o,lsuffix='_e',rsuffix='_o',how='inner'); uc=-101.6 if n[1]=='1' else 101.6; cen=al[(np.abs(al.index.get_level_values(0)-uc)<26)&(np.abs(al.index.get_level_values(1))<51)]; O.append(dict(bar=n,cells=len(al),rms=al.R.std(),err=np.sqrt((al.err**2).mean()),corr=np.corrcoef(j.R_e,j.R_o)[0,1] if len(j)>5 else np.nan,centre=np.average(cen.R,weights=1/cen.err**2) if len(cen) else np.nan,e_centre=1/np.sqrt((1/cen.err**2).sum()) if len(cen) else np.nan,n=al.n.sum(),bar_scale=al.bar_scale.iloc[0]))
    O=pd.DataFrame(O); O.to_csv(H+f'lmap_summary_{SAMP}.csv',index=False); print(O.round(3).to_string())
