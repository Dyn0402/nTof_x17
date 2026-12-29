"""height.py -- height of the source of the capture tracks and of the late 12B tracks in A and C, each compared with its own Geant4 sample (published capsule, pose y -35), so that one number means one capsule.
2D histograms (height on the chamber, height where the line crosses the capsule plane) for |miss| < 15 mm, background = |miss| 45-90 mm of the same window, one free efficiency per chamber row (as capsule_b12_fit.like).
 late   >= 40 ms        = 12B template moved by d + background
 window 8-10 ... ms     = late sample + capture template moved by d + background
 old    the round-1 model (capsule_b12_fit.height: wrap or nose slices made from 12B electrons, ray trace of the drawn capsule on the beam axis), applied to the SIMULATED tracks at -35 and to the data
-> height.csv, height_curves.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from sept26_prelim_analysis import capsule_b12 as B,capsule_profile as Q,capsule_pose as P,capsule_tof as CT,capsule_b12_fit as BF
ARM={'A':2,'C':3}; DEL=np.arange(-24,25,2.); rng=np.random.default_rng(6)
def simh(f,a,reps=1):
    e=pd.read_parquet(f); e=e[e.arm==ARM[a]].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); r=B.resid(a); L=[]
    for _ in range(reps): i=rng.integers(0,len(r),len(e)); r_=r.iloc[i]; L.append(pd.DataFrame(dict(v=e.vm.to_numpy()+r_.dv.to_numpy(),h=e.y0.to_numpy()+r_.dv.to_numpy()-r_.dtv.to_numpy()*P.D_PLANE,x=e.x0.to_numpy()+r_.du.to_numpy()-r_.dtu.to_numpy()*P.D_PLANE,tag=(e.job+e.event.astype(str)).to_numpy())))
    d=pd.concat(L); x0=np.median(d.x[(d.x+12).abs()<40]); d['m']=(d.x-x0).abs(); return d,x0,e
H=lambda v,h:np.histogram2d(v,h,(Q.YB,Q.HB))[0]
def par(x,y):
    i=int(np.argmin(y)); i=min(max(i,2),len(x)-3); c=np.polyfit(x[i-2:i+3],y[i-2:i+3],2); return -c[1]/2/c[0],(1/c[0])**.5 if c[0]>0 else np.nan
if __name__=='__main__':
    out=[];cur=[]
    for a in 'AC':
        c,xc,ec=simh('simtrk.parquet',a,3); b,xb,eb=simh('simb12.parquet',a,2); print(a,'sim x0 capture %.1f 12B %.1f'%(xc,xb),'v-gy',np.median(ec.v-ec.gy),'n',len(ec),len(eb)); tm=lambda s,d:H((s.v+d)[s.m<15],(s.h+d)[s.m<15])+1e-3
        TC={d:tm(c,d) for d in DEL}; TB={d:tm(b,d) for d in DEL}
        d=CT.load('pass1',(a,)); d=d[d['trig_'+a].fillna(False).astype(bool)] if 'trig_'+a in d else d; late=d[d.ms>=40]; x0=CT.crossing(late.pos,late.disp)[0]; m=(d.pos+d.disp-x0).abs(); d=d.assign(m=m,odd=d.run.astype(str).str.extract(r'(\d+)')[0].astype(int).to_numpy()%2)
        W=lambda lo,hi,o=None:(lambda q:(H(q.p0_y[q.m<15],q.hgt[q.m<15]),H(q.p0_y[(q.m>45)&(q.m<90)],q.hgt[(q.m>45)&(q.m<90)])+1e-3))(d[(d.ms>=lo)&(d.ms<hi)&((d.odd==o) if o is not None else True)])
        def scan(lab,N,comp,half='all'):
            y=[]
            for q in DEL: dev,s,g=BF.like(N,comp(q)); y.append(dev); cur.append(dict(arm=a,sample=lab,half=half,d=q,dev=dev))
            v,e=par(DEL,np.array(y)); dev,s,g=BF.like(N,comp(DEL[int(np.argmin(y))])); out.append(dict(arm=a,sample=lab,half=half,n=N.sum(),d=v,err=e*max(1,g**.5),chi2=g,f0=s[0],f1=s[1],y=-35+v)); print(out[-1],flush=True)
        for h,o in (('all',None),('even',0),('odd',1)):
            NL,BL=W(40,75,o); scan('late 12B (12B template)',NL,lambda q:[TB[q],BL],h)
            for lo,hi in ((4,6),(6,8),(8,10),(10,12),(12,16),(16,25),(4,12),(8,25)) if h=='all' else ((4,12),(8,25)):
                N,b_=W(lo,hi,o); scan(f'{lo}-{hi} ms (late + capture template)',N,lambda q:[NL+1e-3,TC[q],b_],h)
        for (lo,hi) in ((4,12),(8,25)):      # error from the finite Geant4 sample (Poisson weights per simulated track) and from the data (Poisson of the histograms)
            NL,BL=W(40,75); N,b_=W(lo,hi); v=[]
            for ib in range(16):
                rr=np.random.default_rng(ib); u,inv=np.unique(c.tag,return_inverse=True); wt=rr.poisson(1,len(u))[inv].astype(float); t2=lambda q:np.histogram2d((c.v+q)[c.m<15],(c.h+q)[c.m<15],(Q.YB,Q.HB),weights=wt[c.m<15])[0]+1e-3; D2=DEL[::2]; Nr=rr.poisson(N); v.append(par(D2,np.array([BF.like(Nr,[NL+1e-3,t2(q),b_],150)[0] for q in D2]))[0])
            v=np.array(v); out.append(dict(arm=a,sample=f'{lo}-{hi} ms bootstrap',half='all',d=np.median(v),err=v.std(ddof=1))); print(out[-1],flush=True)
        out.append(dict(arm=a,sample='birth height: 27Al captures (median, mean)',half='sim',d=ec.oy.median(),err=ec.oy.mean())); out.append(dict(arm=a,sample='birth height: 12B (median, mean)',half='sim',d=eb.oy.median(),err=eb.oy.mean())); print(out[-2:])
        # old model on the simulation and on the data
        T=Q.templates(a,np.random.default_rng(5)); F=lambda y,w:np.tensordot(BF.slices(y,w),T,1)+1e-9; yk,wk=BF.cap_profile(a); x,y,z,w=BF.source(0,0,0,0,0,0,0); side=lambda s:H(s.v[(s.m>45)&(s.m<90)],s.h[(s.m>45)&(s.m<90)])+1e-3; YC=np.arange(-60,1,2.)
        for lab,N,comp in (('old model on simulated 12B at -35',tm(b,0)/2/4,lambda q:[F(y+q,w),F(yk+q,wk),side(b)]),('old model on simulated captures at -35',tm(c,0)/3/4,lambda q:[F(yk+q,wk),side(c)])):
            v=[BF.like(N,comp(q))[0] for q in YC]; p,e=par(YC,np.array(v)); out.append(dict(arm=a,sample=lab,half='all',n=N.sum(),y=p,err=e)); print(out[-1],flush=True)
    pd.DataFrame(out).to_csv('height.csv',index=False); pd.DataFrame(cur).to_csv('height_curves.csv',index=False)
