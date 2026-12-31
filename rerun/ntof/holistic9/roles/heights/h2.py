"""h2.py -- (1) bootstrap of the gap captures (4-12 ms) - late 12B, A and C, data and simulated events resampled; (2) chamber D, late 12B, own Geant4 sample; (3) tracks per capture against the height of the capsule; (4) band crossing in y of late tracks, data against simulation"""
import re
src=open('h1.py').read(); pre=src[:src.index("os.chdir(HERE); out=[]")]; exec(pre)
os.chdir(HERE); out=[]
def boot(d,r): u,inv=np.unique(d.tag,return_inverse=True); return d.wt.to_numpy()*r.poisson(1,len(u))[inv]
def scan(N,comp): 
    G_=DEL[(DEL>=-12)&(DEL<=12)]; y=np.array([BF.like(N,comp(q),120)[0] for q in G_]); return par(G_,y)[0]
def data(a):
    D=CT.load('pass1',(a,)); late=D[D.ms>=40]; x0=CT.crossing(late.pos,late.disp)[0]; D['m']=(D.pos+D.disp-x0).abs(); return D[D.wall] if a=='D' else D
def W(D,lo,hi): z=D[(D.ms>=lo)&(D.ms<hi)]; i,j=z[z.m<15],z[(z.m>45)&(z.m<90)]; return H(i.p0_y,i.hgt),H(j.p0_y,j.hgt)
for a in 'AC':
    c,b=[z[z.m<15] for z in (simh(cap,a,4),simh(b12,a,3))]; D=data(a); NL,BL=W(D,40,75); N,bg=W(D,4,12); r=np.random.default_rng(1); R=[]
    tm=lambda z,w,d:h2w(z.v+d,z.h+d,w)+1e-3
    for i in range(16):
        wb,wc=boot(b,r),boot(c,r); y1=scan(r.poisson(NL),lambda q:[tm(b,wb,q),BL+1e-3]); y2=scan(r.poisson(N),lambda q:[NL+1e-3,tm(c,wc,q),r.poisson(bg)+1e-3]); R.append((-35+y1,-35+y2,y2-y1))
    R=np.array(R); out.append(dict(arm=a,b12=R[:,0].mean(),e_b12=R[:,0].std(ddof=1),cap=R[:,1].mean(),e_cap=R[:,1].std(ddof=1),gap=R[:,2].mean(),e_gap=R[:,2].std(ddof=1))); print(out[-1],flush=True)
    # acceptance against height: all simulated capture electrons, moved by d (chamber edge, angle gate, plastic)
    e=cap[cap.arm=={'A':2,'C':3}[a]]; f=lambda d:((e.vm+d).abs()<190).to_numpy()&B.inside(a,e.um,e.vm+d,e.tu,e.tv); n0=f(0).sum(); print(a,'capture tracks kept, capsule moved by d:',{d:round(f(d).sum()/n0,3) for d in(-8,-4,-3,0)},'(losses only)',{d:round(1/(f(d).sum()/n0),3) for d in(3,4,8)})
    for lab,d in(('data',D[D.ms>=40]),):
        q=d[d.m<15]; print(a,'band crossing in y, data',np.round(CT.crossing(q.p0_y,q.hgt-q.p0_y)[:2],2),'simulated at -35',np.round(CT.crossing(b.v,b.h-b.v)[:2],2))
# D
L=[]; import glob
SCC=__import__('scint_cal'); base=G+'holistic3/xs/nosheet/sim/pubd_1'; A=pd.read_parquet(base+'_arms.parquet'); t=pd.read_parquet(base+'_tracks.parquet'); t=t[t.full&(t.arm==0)&(t.tu.abs()<.5)&(t.tv.abs()<.5)].copy(); t['um']=t.u+t.tu*(35.1-t.w); t['vm']=t.v+t.tv*(35.1-t.w); t=t[(t.um.abs()<200)&(t.vm.abs()<200)]
q=-t.gx/t.px; t['y0']=t.gy+q*t.py; t['x0']=t.gz+q*t.pz; print('D sign check v against gy',np.corrcoef(t.v,t.gy)[0,1],'median crossing',t.x0.median(),t.y0.median())
z=A[A.arm==0]
for sd in range(4): tr=np.asarray(SCC.triggers(z[['pL','pR']].to_numpy(float),z[['g0','g1','g2','g3']].to_numpy(float),'D',np.random.default_rng([sd,0,1]))[0]); L.append(t.merge(z[tr][['event','arm']],on=['event','arm']).assign(seed=sd))
e=pd.concat(L).sort_values('own_p',ascending=False).drop_duplicates(['seed','event']); r=B.resid('A'); E=[]
sg=np.sign(np.corrcoef(e.tv,e.py/np.abs(e.px))[0,1]); print('sign',sg,len(e))
for _ in range(3): k=r.iloc[rng.integers(0,len(r),len(e))]; E.append(pd.DataFrame(dict(v=e.vm.to_numpy()+k.dv.to_numpy(),h=e.y0.to_numpy()+k.dv.to_numpy()-k.dtv.to_numpy()*P.D_PLANE,x=e.x0.to_numpy()+k.du.to_numpy()-k.dtu.to_numpy()*P.D_PLANE,wt=1.,tag=e.event.astype(str).to_numpy())))
d=pd.concat(E,ignore_index=True); d['m']=(d.x-np.median(d.x[(d.x+10).abs()<40])).abs(); d=d[d.m<15]; D=data('D'); NL,BL=W(D,40,75); rr=np.random.default_rng(2); R=[-35+scan(rr.poisson(NL),lambda q:[h2w(d.v+q,d.h+q,w)+1e-3,BL+1e-3]) for w in [boot(d,rr) for _ in range(16)]]; out.append(dict(arm='D',b12=np.mean(R),e_b12=np.std(R,ddof=1))); print(out[-1])
pd.DataFrame(out).to_csv('h2.csv',index=False)
