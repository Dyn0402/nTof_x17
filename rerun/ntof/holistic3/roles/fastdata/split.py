"""split.py -- 12B part and capture part of the B4C (and lead) runs relative to 3He of the same week, per plastic energy cut. July amplitudes are mapped to production amplitudes bar by bar with the 3He spectrum (equal target, equal spectrum; handles compression).
3He(t) = Cap(t) + A12 exp(-t/29.14); A12 per cut from production at 40-78 ms. target(t) = R Cap(t) + x A12 exp(-t/29.14), fit of R and x in 6-20 ms. -> split.csv"""
from ratio import *
L0={c:load(c) for c in('prod','3Hew','B4C','Pb')}; MAP={}
for n in BARS:
    a,b=ARM.index(n[0]),int(n[1]); f=lambda c:(lambda d:np.sort(d[(d.arm==a)&(d.bar==b)&(d.t_us>4e3)&(d.t_us<2e4)&(d.w>=WT[a])&(d.sg>0)].p.to_numpy()))(L0[c]); g=GG.loc[n,'3Hew']; x,y=f('3Hew'),f('prod'); p0=85.; y=y[y>=p0]; x=x[x>=p0*g]; q=1-np.geomspace(1,40/len(x),60); MAP[n]=(np.quantile(x,q),np.quantile(y,q))
def E2(c,smear=0):
    d=L0[c]; d=d[(d.w>=WT[d.arm])]; b=np.array([ARM[a]+str(k) for a,k in zip(d.arm,d.bar)]); E=np.zeros(len(d))
    for n in BARS:
        m=b==n; p=d.p[m].to_numpy()
        if c!='prod': u,v=MAP[n]; p=np.where(p<u[0],0,np.where(p>u[-1],p*v[-1]/u[-1],np.interp(p,u,v)))
        E[m]=S.plastic_MeV(p,n)[0]
    return E,d.t_us.to_numpy()/1e3,d.sg.to_numpy(),b,d
if __name__=='__main__':
    Ec,ac=cos(); NB=pd.read_csv('cache/bunches.csv').groupby('cfg').nb.sum(); T=np.array([6,7,8,9,10,12,14,17,20.]); ex=np.exp(-T[:-1]/29.14)-np.exp(-T[1:]/29.14); D={c:E2(c) for c in L0}; rows=[]
    hw={n:float(S.plastic_MeV(S.edge(n),n)[0]) for n in BARS}
    for sel in('all','A','B','C','D'):
      for e in('hw',3.3,4,5,6,7,7.75):
        def cnt(c,B):
            E,t,s,b,d=D[c]; k=(E>=np.array([hw.get(x,99) for x in b])) if e=='hw' else E>=e
            if sel!='all': k&=np.char.startswith(b.astype(str),sel)
            ca=(Ec>= (2.6 if e=='hw' else e))&((ac==ARM.index(sel)) if sel!='all' else True); cb=ca.sum()/LV*np.diff(B)*NB[c]
            return np.histogram(t[k],B,weights=s[k])[0]-cb,np.histogram(t[k],B)[0]+1
        y,v=cnt('prod',np.array([40.,78.])); A12=y[0]/Q('prod')/(np.exp(-40/29.14)-np.exp(-78/29.14)); eA=v[0]**.5/y[0]
        h,vh=cnt('3Hew',T); h,vh=h/Q('3Hew'),vh/Q('3Hew')**2; p,vp=cnt('prod',T); p,vp=p/Q('prod'),vp/Q('prod')**2
        for ref,(r,vr) in(('3Hew',(h,vh)),('prod',(p,vp))):
          for c in('B4C','Pb'):
            z,vz=cnt(c,T); z,vz=z/Q(c),vz/Q(c)**2; cap=r-A12*ex; 
            for lo in(0,2,4):
                X=np.stack([cap,A12*ex],1)[lo:]; w=1/(vz+.09*vr)[lo:]; Cv=np.linalg.inv((X*w[:,None]).T@X); q=Cv@((X*w[:,None]).T@z[lo:]); rows.append(dict(cfg=c,ref=ref,sel=sel,cut=e,t0=T[lo],A12=A12,eA=eA,f12=(A12*ex)[lo:].sum()/r[lo:].sum(),R=q[0],eR=Cv[0,0]**.5,x=q[1],ex=np.hypot(Cv[1,1]**.5,q[1]*eA),chi2=((z[lo:]-X@q)**2*w).sum(),ndf=len(w)-2))
    R=pd.DataFrame(rows); R.to_csv('split.csv',index=False); pd.set_option('display.width',200); print(R[(R.sel=='all')&(R.t0<9)].round(3).to_string()); print(R[(R.sel!='all')&(R.t0==6)&(R.ref=='3Hew')&(R.cfg=='B4C')&R.cut.isin([3.3,5,6])].round(3).to_string())
