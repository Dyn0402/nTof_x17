"""h1.py -- capsule height from late 12B and from captures, r5 tables, captures simulated at the turned beam (ref7 n1-n5), 12B births reweighted to the turned beam (19.65 m).
Then the old fit (capsule_b12_fit.height) turned into the new one ingredient by ingredient. One number = y of the capsule centre (drawn = 0)."""
import sys,os,glob; os.environ['EAR2_OLD_BEAM']='0'; C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; sys.path[:0]=[C4]
import numpy as np,pandas as pd; HERE=os.getcwd(); os.chdir(C4)
import simcap as SC; import height as HT
from height import B,Q,P,CT,BF,H,par
G='/media/ucla/work/ntof_pass2/'
rng=np.random.default_rng(11); DEL=np.arange(-24,25,2.)
def simh(e,a,reps):
    e=e[e.arm=={'A':2,'C':3}[a]].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); r=B.resid(a); L=[]
    for _ in range(reps):
        q=r.iloc[rng.integers(0,len(r),len(e))]; L.append(pd.DataFrame(dict(v=e.vm.to_numpy()+q.dv.to_numpy(),h=e.y0.to_numpy()+q.dv.to_numpy()-q.dtv.to_numpy()*P.D_PLANE,x=e.x0.to_numpy()+q.du.to_numpy()-q.dtu.to_numpy()*P.D_PLANE,ox=e.ox.to_numpy(),oy=e.oy.to_numpy(),oz=e.oz.to_numpy(),ov=e.ov.astype(str).to_numpy(),op=e.op.astype(str).to_numpy(),wt=e.wt.to_numpy(),tag=(e.job+e.event.astype(str)).to_numpy())))
    d=pd.concat(L,ignore_index=True); x0=np.median(d.x[(d.x+12).abs()<40]); d['m']=(d.x-x0).abs(); return d
h2w=lambda v,h,w:np.histogram2d(v,h,(Q.YB,Q.HB),weights=w)[0]
cap=pd.concat([SC.load(G+'holistic8/ref7/g4/n?_arms.parquet')[2]]); cap['wt']=1.
capo=SC.load('sim/al_*_arms.parquet')[2]; capo['wt']=1.
b12=pd.read_parquet('simb12.parquet')
# 12B weights: births of v_pubd (old beam) -> turned beam. ratio of densities in x,z at the birth point
v=pd.read_csv(G+'holistic3/xs/new/v_pubd.csv'); print('v_pubd',v.describe().round(1).loc[['mean','50%','std']].to_string())
# uniform-in-carbon reference: same geometry, get old weights by the density of old beam. fast centre from capsule axis: old (10.9,7.0) pipe axis offset, OLD_BEAM dens
def olddens(x,z):
    import importlib
    BF.beam.cache_clear(); BF.OLD_BEAM=True; o=BF.dens(x,z); BF.OLD_BEAM=False; BF.beam.cache_clear(); return o
AX=(-14.78,-9.51)   # capsule axis at s=0
PO=(10.9,7.0); PN=(7.9,6.1)
bx,bz=b12.ox.to_numpy(float),b12.oz.to_numpy(float)
o=olddens(bx-AX[0]-PO[0],bz-AX[1]-PO[1]); n=BF.dens(bx-AX[0]-PN[0],bz-AX[1]-PN[1]); w=n/np.maximum(o,o.max()*1e-3); w/=w.mean(); b12['wt']=np.clip(w,0,8); print('12B weight spread',np.percentile(w,[1,16,50,84,99]).round(2),'mean birth y old %.1f new %.1f'%(b12.oy.mean(),np.average(b12.oy,weights=b12.wt)))
os.chdir(HERE); out=[]; YR=(Q.YB[1:]+Q.YB[:-1])/2
def add(**k): out.append(k); print({a:(round(float(b),2) if isinstance(b,(float,np.floating)) else b) for a,b in k.items()},flush=True)
for a in 'AC':
    S={k:simh(e,a,r) for k,e,r in (('cap',cap,8),('capo',capo,3),('b12',b12,3))}; Sb=S['b12']; S['b12o']=Sb.assign(wt=1.)
    T=lambda k,d,rows=None:(lambda s:h2w((s.v+d),(s.h+d),s.wt)+1e-3)(S[k][S[k].m<15])
    TT={k:{d:T(k,d) for d in DEL} for k in S}
    D=CT.load('pass1',(a,)); D['run_n']=D.run.astype(str).str.extract(r'(\d+)')[0].astype(int)
    from sept26_prelim_analysis import pass1_tracks as P1
    # own-arm trigger flag via wall_X column (load) ; CT.load gives wall, no trig: use wall of the arm
    late=D[D.ms>=40]; x0=CT.crossing(late.pos,late.disp)[0]; D['m']=(D.pos+D.disp-x0).abs()
    def W(lo,hi,q=None):
        z=D[(D.ms>=lo)&(D.ms<hi)]; z=z if q is None else z[q(z)]; i,j=z[z.m<15],z[(z.m>45)&(z.m<90)]; return H(i.p0_y,i.hgt),H(j.p0_y,j.hgt)+1e-3
    def fit(N,comp,grid=DEL,ex=slice(None)):
        y=np.array([BF.like(N[ex],[c[ex] for c in comp(q)])[0] for q in grid]); c,e=par(grid,y); g=BF.like(N[ex],[c_[ex] for c_ in comp(grid[int(y.argmin())])]); return c,e*max(1,g[2]**.5),g[2],g[1]
    for sel,q in (('all',None),('wall',lambda z:z.wall),('odd runs',lambda z:z.run_n%2==1),('even runs',lambda z:z.run_n%2==0)):
        NL,BL=W(40,75,q)
        for k in ('b12','b12o'): y,e,g,f=fit(NL,lambda d:[TT[k][d],BL]); add(arm=a,step='12B late, own sample',sample=k,sel=sel,y=-35+y,err=e,chi2=g)
        for lo,hi in ((4,8),(8,12),(4,12),(12,20)):
            N,b=W(lo,hi,q)
            for k in ('cap','capo') if sel=='all' else ('cap',): y,e,g,f=fit(N,lambda d:[NL+1e-3,TT[k][d],b]); add(arm=a,step=f'captures {lo}-{hi} ms, own sample',sample=k,sel=sel,y=-35+y,err=e,chi2=g,frac=f[1])
    # ---- restricted rows of the chamber (angle bias by row)
    NL,BL=W(40,75); 
    for lab,ex in (('|y|<100',np.abs(YR)<100),('y<0',YR<0),('y>0',YR>0),('|y|<60',np.abs(YR)<60)):
        y,e,g,f=fit(NL,lambda d:[TT['b12'][d],BL],ex=ex); add(arm=a,step='12B late, rows '+lab,sample='b12',sel='all',y=-35+y,err=e,chi2=g)
        N,b=W(4,12); y,e,g,f=fit(N,lambda d:[NL+1e-3,TT['cap'][d],b],ex=ex); add(arm=a,step='captures 4-12 ms, rows '+lab,sample='cap',sel='all',y=-35+y,err=e,chi2=g)
    # ---- old fit, ingredient by ingredient
    Tm=Q.templates(a,np.random.default_rng(5)); F=lambda y,w_:np.tensordot(BF.slices(y,w_),Tm,1)+1e-9; yk,wk=BF.cap_profile(a); _,yw,_,ww=BF.source(0,0,0,0,0,0,0); GR=np.arange(-60,-9,2.)
    y,e,g,f=fit(NL,lambda d:[F(yw+d,ww),F(yk+d,wk),BL],GR); add(arm=a,step='L1 old 12B fit: drawn wrap + nose part',y=y,err=e,chi2=g,frac=f[1])
    y,e,g,f=fit(NL,lambda d:[F(yw+d,ww),BL],GR); add(arm=a,step='L2 no nose part',y=y,err=e,chi2=g)
    z=S['b12'][S['b12'].op=='Radioactivation'] if (S['b12'].op=='Radioactivation').any() else S['b12']
    y,e,g,f=fit(NL,lambda d:[F(z.oy.to_numpy()+35+d,z.wt.to_numpy()),BL],GR); add(arm=a,step='L3 births of the Geant4 12B, same slices',y=y,err=e,chi2=g)
    N,b=W(6,12)
    y,e,g,f=fit(N,lambda d:[NL+1e-3,F(yk+d,wk),b],GR); add(arm=a,step='C1 old capture fit 6-12 ms: drawn nose, beam on axis, 12B electrons',y=y,err=e,chi2=g,frac=f[1])
    c=cap; al=pd.read_csv(G+'holistic8/ref7/pts_new.csv',comment='#'); y,e,g,f=fit(N,lambda d:[NL+1e-3,F(al.y.to_numpy()+35+d,np.ones(len(al))),b],GR); add(arm=a,step='C2 capture places of today (turned beam, real wall, lean), 12B electrons',y=y,err=e,chi2=g,frac=f[1])
    z=S['cap']; sb=lambda k:(lambda s:H(s.v[(s.m>45)&(s.m<90)],s.h[(s.m>45)&(s.m<90)])+1e-3)(S[k])
    y,e,g,f=fit(N,lambda d:[NL+1e-3,TT['cap'][d],b]); add(arm=a,step='C3 + electrons of captures (their own places of birth, energy, scattering)',y=-35+y,err=e,chi2=g,frac=f[1])
    print(a,'mean capture y rel. capsule: drawn %.1f, today %.1f'%(np.average(yk,weights=wk),al.y.mean()+35),'wrap drawn %.1f'%np.average(yw,weights=ww),'12B births %.1f'%(np.average(S['b12'].oy,weights=S['b12'].wt)+35),'electron births of captures',S['cap'].oy.mean()+35,flush=True); print(S['cap'].ov.value_counts(normalize=True).head(6).round(3).to_dict())
pd.DataFrame(out).to_csv('h1.csv',index=False)
