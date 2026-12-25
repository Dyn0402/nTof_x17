"""c2.py [1|2|both] -- different-chamber pairs. Counts in time windows and cuts for one half of the runs, with expected cosmics (beam-off, live time) and accidentals (mixing of singles, normalised with the measured unrelated-track fraction)."""
from lib import *; from cross_tab import lines,axis_miss,CAP,AX; import sys
half=sys.argv[1] if len(sys.argv)>1 else '1'; OFFH=52.9*3600.
J=pd.read_parquet('cache/cross_beam.parquet'); K=pd.read_parquet('cache/cross_cosmic.parquet'); T=pd.read_parquet('cache/ev_beam.parquet')
runs=sorted(J.run.astype(str).unique(),key=lambda r:int(r[4:])); sel={'1':runs[::2],'2':runs[1::2],'both':runs}[half]
S=load(['p0_x','p0_y','p0_z','d_x','d_y','d_z'],arms='ACD',lo=5); S['arm']=S.arm.astype(str); hs=S.run.astype(str).isin(sel).to_numpy(); share=hs.mean(); S=S[hs]; J=J[J.run.astype(str).isin(sel)]; T=T[T.ev.isin(S.ev.unique())]
L=pd.read_csv('../trigger/livetime.csv'); W=[(5,8),(8,12),(12,25),(25,76)]; U=pd.read_csv('dt0_fit_b.csv'); u=lambda a,w:np.average(U[(U.arm==a)&U.win.isin(w)].unrel)/100
UW={(5,8):['5-6','6-8'],(8,12):['8-10','10-12'],(12,25):['12-25'],(25,76):['25-76']}; rng=np.random.default_rng(5); B=[0,60,90,109,130,160,180]; out=[]
def base(d): return (d.dt.abs()<150)
def sig(d): return base(d)&(d.doca<20)&(d.vax<20)&((d.vy-CAP[1]).abs()<45)
def mixing(a,c,lo,hi,n=400000):
    x=S[(S.arm==a)&(S.ms>=lo)&(S.ms<hi)]; y=S[(S.arm==c)&(S.ms>=lo)&(S.ms<hi)]; i,j=rng.integers(len(x),size=n),rng.integers(len(y),size=n); P=lambda q,k:q[['p0_x','p0_y','p0_z']].to_numpy(float)[k]
    def D(q,k): d=q[['d_x','d_y','d_z']].to_numpy(float)[k]; return d/np.linalg.norm(d,axis=1)[:,None]
    P1,P2,D1,D2=P(x,i),P(y,j),D(x,i),D(y,j)
    for p,d in((P1,D1),(P2,D2)): d*=np.sign((p*d).sum(1))[:,None]
    m=pd.DataFrame(dict(dt=rng.uniform(-300,300,n))); m['doca'],V,b=lines(P1,D1,P2,D2); m['open']=np.degrees(np.arccos(np.clip(b,-1,1))); w=V-CAP; m['vax']=np.linalg.norm(w-(w@AX)[:,None]*AX,axis=1); m["vy"]=V[:,1]; return m
def flip(d):                                               # opening angle with both tracks outwards (the stored angle)
    return d.open
def main():
    for p in('AC','AD','CD'):
        for lo,hi in W:
            j=J[(J.pair==p)&(J.ms>=lo)&(J.ms<hi)]; k=K[K.pair==p]; l=L[(L.lo>=lo)&(L.hi<=hi)]; liv=l.live_ms.sum()/1e3*share; cs=liv/OFFH
            na=((T.arm==p[0])&(T.ms>=lo)&(T.ms<hi)).sum(); nc=((T.arm==p[1])&(T.ms>=lo)&(T.ms<hi)).sum(); ua,uc=(u(x,UW[lo,hi]) if x!='D' else u('C',UW[lo,hi]) for x in p); ac=na*uc+nc*ua; m=mixing(p[0],p[1],lo,hi)
            for nm,f in(('all',lambda d:d.open>=0),('prompt',base),('signal',sig),('signal>109',lambda d:sig(d)&(d.open>109)),('signal 109-150',lambda d:sig(d)&d.open.between(109,150))):
                n=f(j).sum(); out.append(dict(pair=p,lo=lo,hi=hi,cut=nm,data=n,cosmic=f(k).sum()*cs,cos_err=max(f(k).sum(),1)**.5*cs,accid=f(m).mean()*ac,tracked=na+nc))
    R=pd.DataFrame(out); R['excess']=R.data-R.cosmic-R.accid; R['err']=np.sqrt(R.data+R.cos_err**2+(.3*R.accid)**2); print('half',half,'share',round(share,3)); print(R.round(1).to_string(index=False)); R.to_csv(f'cross_counts_{half}.csv',index=False)
if __name__=='__main__': main()
