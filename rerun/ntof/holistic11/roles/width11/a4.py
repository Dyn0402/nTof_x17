"""a4.py -- V per cell with two fits (joint spline fit 'new', first fit 'old'), each CALIBRATED in the same cell by smoothed bootstrap at V = 10, 20, 30, 40 (real number of decays and of data tracks). Error = scatter of the calibration.
Beam variants: sim only, V of (variant + 20 mm2) against page minus the same for page. Replaces a3.py. -> a4_cells.csv"""
from beamw import *
import lib11,sys
EB=[3,3.5,4,5,9]; HB=[-45,-5,25,38,60]; XB=[-95,-70,-45,-20,0,15,50,72,95]; VT=(10.,20.,30.,40.); NR=10
FIT=dict(new=fitb,old=lib11.fitb_old); VN=('wide10','wide20','half','slowplace','centred','even')
def job(z):
    a,cs=z; rng=np.random.default_rng(ord(a)+5+len(cs)); d=dat(a); q=load(a); s=(q.s0+q.e).to_numpy(float); w0=weight(q,VAR['page']); O=[]; bb=(q.bx*(1 if a=='A' else -1) if a!='D' else -q.bz).to_numpy(float); sc_=q.s0.to_numpy(float)-bb/np.sqrt(1+q.tx.to_numpy(float)**2)
    for by,e0,e1,l,h in cs:
        sel=lambda t:(t.E.between(e0,e1)&(t.x.between(l,h) if by=='x' else t.yt.between(l,h))).to_numpy()
        kd,ks=sel(d),sel(q); ds=d.s[kd].to_numpy(); S=s[ks]; id_=q.id[ks].to_numpy(); u=pd.factorize(id_)[0]; n=u.max()+1; w=ew(d.E[kd],q.E[ks],w0[ks]); nd=min(len(ds),150000)
        o=dict(arm=a,by=by,lo=e0,hi=e1,lo2=l,hi2=h,nd=len(ds),ndec=n,S=r68(sc_[ks],w)**2,G=np.average((17.3/q.pb[ks])**2,weights=w),Ed=d.E[kd].mean())
        ordr=np.argsort(u,kind='stable'); st=np.searchsorted(u[ordr],np.arange(n+1)); B={f:[] for f in FIT}
        for r in range(NR):
            b=rng.integers(0,n,n); idx=np.concatenate([ordr[st[i]:st[i+1]] for i in b]); ids=np.repeat(np.arange(n),st[b+1]-st[b]); t=S[idx]+rng.normal(0,3,n)[ids]
            for V in VT:
                x=S[rng.choice(len(S),nd,p=w/w.sum())]+np.sqrt(9+V)*rng.normal(size=nd)
                for f,F in FIT.items(): B[f].append((V,F(x,t,w[idx],ids)['V']))
        for f,F in FIT.items():
            p=F(ds,S,w,id_); b=np.array(B[f]); c=np.polyfit(b[:,0],b[:,1],1); sd=np.sqrt(np.mean([np.var(b[b[:,0]==V,1],ddof=1) for V in VT[1:3]])); o[f+'_raw']=p['V']; o[f]=(p['V']-c[1])/c[0]; o['e_'+f]=np.hypot(sd,np.sqrt(1/NR)*sd)/c[0]; o['slope_'+f]=c[0]; o['bias20_'+f]=np.polyval(c,20)-20
            if f=='new': o['chi2']=p['chi2']; o['ndf']=p['ndf']; o['bg']=p['bg']
        U=rng.random(300000); Z=rng.normal(size=300000)*20**.5
        def toy(v): c=np.cumsum(v); return S[np.searchsorted(c,U*c[-1]).clip(0,len(S)-1)]+Z
        base=lib11.fitb_old(toy(w),S,w,id_)['V']
        for v in VN: o['d_'+v]=lib11.fitb_old(toy(ew(d.E[kd],q.E[ks],weight(q,VAR[v])[ks])),S,w,id_)['V']-base
        O.append(o)
    return O
if __name__=='__main__':
    from multiprocessing import Pool
    J=[]
    for a in 'ACD':
        J+=[(a,[('EH',e0,e1,l,h)]) for e0,e1 in zip(EB[:-1],EB[1:]) for l,h in zip(HB[:-1],HB[1:])]+[(a,[('all',3,9,-500,500)])]+[(a,[('x',3,9,l,h)]) for l,h in zip(XB[:-1],XB[1:]) if not(a=='C' and 0<=l<50) and not(a=='D' and 0<=l<50)]
    with Pool(3) as p: R=pd.DataFrame(sum(p.map(job,J,chunksize=1),[]))
    R.to_csv('a4_cells.csv',index=False)
