"""model3.py = model2.py with the corrections of 29 December, afternoon: (1) shares of 12B and of captures per arm from the lifetime fit with live time (captrk/rates.csv), the rest is cosmics; (2) early efficiency of the second chamber (fu_eff.csv); (3) the 43 mrad of the electrons also for the 12B and Al electrons (fu_digi.py); (4) live seconds of live2.csv; (5) Al sample sim12/ (12 g fibre) once complete.
model2.py [look] -- expected two-chamber pairs with the July geometry (no rear sheet, published liner + 12 g fibre, beam (10.9,7.0)); angular distribution per pair of arms. Without `look` it prints no data of the signal region.
Components: unrelated tracks (displaced time), cosmics (beam off), crossing electrons (Geant4 shape, side band 150-180 deg as norm), two electrons of one 12B decay, two electrons of one 27Al capture (cascade photons; internal pairs of the 7.72 MeV line), 3He internal pairs (printed by sens.py).
-> model2.csv, model2_sum.csv, look.csv"""
import sys; from simlib import *; from lib import load,PAIRS,OPP,TW; from tailtest import crossing,spec,FLD,BOFF; LIVE=pd.read_csv('live2.csv').live_s.to_numpy()
LOOK='look' in sys.argv; opt=dict(x.split('=') for x in sys.argv[1:] if '=' in x); TAG=opt.get('tag',''); KIND=opt.get('kind','cos'); S0=float(opt.get('s',.043)); NORM=float(opt.get('norm',.25)); EO=np.arange(100,181,10.); EN=np.arange(30,141,10.); REGN=pd.read_csv('region.csv').set_index('pair') if opt.get('edges')=='region' else None; edges=lambda p:np.array([REGN.lo[p],REGN.hi[p]]) if REGN is not None else (EO if p in OPP else EN)   # edges=region: one bin per pair = the X17 region, exact
_r=pd.read_csv('../captrk/rates.csv'); _r=_r[(_r.half=='all')&(_r.sel=='all')]; _g=lambda a,c,lo,hi: (lambda z:(z.n*z[c]/z.rate).sum()/z.n.sum())(_r[(_r.arm==a)&(_r.lo>=lo)&(_r.hi<=hi)])
SL=((8,12),(12,25),(25,74)); SHB={(a,s):_g(a,'b',*SL[s]) for a in 'AC' for s in range(3)}; SHC={(a,s):max(_g(a,'cap',*SL[s]),0) if s<2 else 0. for a in 'AC' for s in range(3)}; ESH=[_g('A','scap',8,12),_g('A','scap',12,25),.002]
for s in range(3):
    for q in (SHB,SHC): q['B',s]=q['D',s]=(q['A',s]+q['C',s])/2          # B, D: mean of A and C
_d=float(opt.get('dshare',0.))                                           # variant: shift of the capture share in units of its error
for a in 'ABCD':
    for s in range(2): SHC[a,s]+=_d*ESH[s]; SHB[a,s]-=_d*ESH[s]
F12=[(SHB['A',s]+SHB['C',s])/2/((SHB['A',s]+SHB['C',s]+SHC['A',s]+SHC['C',s])/2) for s in range(3)]; _e=pd.read_csv('fu_eff.csv').set_index(['trigger','win']).rel_eff_second; EE=lambda x,s: 1. if s==2 else float(_e[x if x in 'AC' else 'A','8-12' if s==0 else '12-26']); ID=dict(A=2,B=1,C=3,D=0); NB=[(x,y) for x in 'ABCD' for y in 'ABCD' if x!=y and x+y not in ('AC','CA','BD','DB')]
N=pd.concat([pd.read_csv(f) for f in glob.glob('cache/n/*.csv')]); N['s']=N.w.map({0:0,1:1,2:1,3:2,4:2}); K=N[N.trg==N.arm.map(dict(A=0,B=1,C=2,D=3))].groupby(['arm','s']).n.sum()
T=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/tables/before_after.csv'); T=T[T.lo_ms>=26]; q=T.assign(t=T.own_triggers_new*T.tracked_per_own_new).groupby('arm')[['t','own_triggers_new']].sum(); EFFD=q.t/q.own_triggers_new
X3='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
def pool(d,N): return dict(den={a:(d.tr&d.trk&(d.arm==i)).sum()/N for a,i in ID.items()},trg={a:(d.tr&(d.arm==i)).sum()/N for a,i in ID.items()})
def twoe(j,den,Nd,x,y,rep=40):
    """ordered: trigger+track in x, track+wall in y; per tracked own trigger of x; neighbours = mean of the eight ordered neighbour pairs, smeared with the errors of x and y"""
    src=NB if (x,y) in NB else [(x,y)]; O=[]
    for u,v in src:
        z=j[(j.arm1==ID[u])&(j.arm2==ID[v])].reset_index(drop=True)
        if len(z)==0: continue
        m=smear(z,KIND,S0,rep=rep,names=x+y); m['w']*=z.h.to_numpy()[m.k]*z.wt.to_numpy()[m.k]/(Nd*den[u]*len(src)); m['id']=z.id.to_numpy()[m.k]*16+ID[u]*4+ID[v]; O.append(m)
    return pd.concat(O) if O else pd.DataFrame(dict(open=[],sig=[],sb=[],w=[],id=[]))
def build():
    R={}
    b0=[X3+'B2_1',X3+'pubd_1',X3+'meas_1',X3+'meas_2',X3+'drawn_1',X3+'drawn_2',X3+'A2_1']; d0,n0=read(b0[:1]); P0=pool(d0,n0); R['share']={a:P0['den'][a]/P0['trg'][a] for a in 'ABCD'}; print('12B in the wrap, own triggers per 1000 decays',{a:round(1e3*v,2) for a,v in P0['trg'].items()},'share with a track',{a:round(v,3) for a,v in R['share'].items()})
    J=[];Nd=0
    d1,n1=read(b0); j=twoarm(d1); j['id']+=10**12; J.append(j); Nd+=n1; b=runs('b12_*')
    if b: d,n=read(b,seed=2); J.append(twoarm(d)); Nd+=n
    j=pd.concat(J,ignore_index=True); j['wt']=1.; nb=[(ID[x],ID[y]) for x,y in NB]; k=[(a,b) in nb for a,b in zip(j.arm1,j.arm2)]; print('12B decays %.2e, ordered pairs neighbours %d, opposite %d'%(Nd,sum(k),len(j)-sum(k))); R['b12']=(j,P0['den'],Nd)
    b=sorted(f[:-6] for f in glob.glob('sim12/a12_*_n.txt')) if opt.get('al')=='12' else runs('al_*')
    if b:                                               # mixed singles of independent captures give the shape; the direct pairs of the cascades, all ordered pairs together, give the size
        d,n=read(b,seed=3); P=pool(d,n); dj=twoarm(d); rng=np.random.default_rng(3); MX=[]; M=20000; pred=0
        for x in range(4):
            for y in range(4):
                if x==y: continue
                t=d[d.tr&d.trk&(d.arm==x)]; q=d[d.trk&d.wall&(d.arm==y)]; u=t.iloc[rng.integers(0,len(t),M)].reset_index(drop=True); v=q.iloc[rng.integers(0,len(q),M)].reset_index(drop=True); z=pd.concat([u.add_suffix('1'),v.add_suffix('2')],axis=1); e=(z.ke1+z.ke2<7.2).to_numpy(); z['id']=np.arange(M)+M*(4*x+y); z['h']=1.; z['wt']=len(q)/n*len(t)/M; pred+=len(q)/n*len(t)*e.mean(); MX.append(z[e])
        MX=pd.concat(MX,ignore_index=True); OP=lambda z:((z.arm1+z.arm2==5)|(z.arm1+z.arm2==1)); cb=sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic4/captrk/sim2/al_*_n.txt')); dc,nc=read(cb,seed=8); jc=twoarm(dc); mo=MX[OP(MX)].copy(); po=mo.wt.sum(); pc=mo.wt[mo.arm1>1].sum()*nc/n; N12=opt.get('al')=='12'; do=int(OP(dj).sum())+(0 if N12 else len(jc)); c=do/(po+(0 if N12 else pc)); ec=1/np.sqrt(max(do,1)); mo['wt']*=c; dn=dj[~OP(dj)].copy(); dn['wt']=1.; dn['h']=dn.h
        print('Al captures %.1e (+ %.1e A,C only), tracked own triggers per 1e5 %s; direct ordered pairs: neighbours %d (mixed singles %.1f), opposite %d (mixed %.1f), factor %.2f +- %.2f'%(n,nc,{a:round(1e5*v,1) for a,v in P['den'].items()},len(dn),MX.wt[~OP(MX)].sum(),do,po+pc,c,c*ec)); R['alc']=(c,ec); R['al']=(pd.concat([dn,mo],ignore_index=True),P['den'],n)
    for m in ('alm1','ale1'):
        b=runs(m+'_*')
        if b and 'al' in R: d,n=read(b,seed=4); j=twoarm(d); j['wt']=.5*.27*(.00216 if m=='alm1' else .0031); R[m]=(j,R['al'][1],n); print(m,'pairs born',n,'ordered pairs',len(j))
    J=crossing(); J=J.assign(nbr=~(((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2)))); R['X']=J; return R
def run(R):
    J=R['X']; ac=J[~J.nbr].reset_index(drop=True); nb=J[J.nbr].reset_index(drop=True); print('crossing: neighbour / opposite weight %.4f'%(J.wt[J.nbr].sum()/J.wt[~J.nbr].sum()),'events',len(nb),len(ac)); M={p:smear(ac,KIND,S0,names=p) for p in ('AC','BD')}; Mn={p:smear(nb,KIND,S0,names=p) for p in PAIRS if p not in OPP}
    d=load(); d=d[d.w>=0].drop_duplicates(['run','sub','pid','inn','off']); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; bb=(o.doca<20)&(o.vy.abs()<45); o=o.assign(sig=bb&(o.vax<20),sb=bb&o.vax.between(30,60)); eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}; print('track efficiency for a crossing electron',{a:round(v,3) for a,v in eff.items()}); O=[]; TE={(k,p):None for k in ('b12','al','alm1','ale1') for p in PAIRS}
    for k in ('b12','al','alm1','ale1'):
        if k in R:
            for p in PAIRS: TE[k,p]=[twoe(R[k][0],R[k][1],R[k][2],x,y,rep=2 if k=='al' and p in OPP else 40) for x,y in (p,p[::-1])]
    def te(k,p,s,reg,a,b):
        if TE[k,p] is None: return 0.,0.
        t=v=0
        for m,x,y in zip(TE[k,p],(p[0],p[1]),(p[1],p[0])):
            f=(SHB if k=='b12' else SHC)[x,s]*EE(x,s); z=m[m[reg].astype(bool)&(m.open>a)&(m.open<=b)]; c=f*K[x,s]*eff[y]; t+=c*z.w.sum(); v+=c*c*(z.groupby('id').w.sum()**2).sum()
        return t,v**.5
    xsb={}
    for s in range(3):
        for p in PAIRS:
            if 'D' in p and s<2: continue
            q=d[(d.w==s)&(d.pair==p)]; E=edges(p); cos=lambda reg,a,b:(o[reg]&(o.open>a)&(o.open<=b)).sum() if p=='AC' else 0; f=LIVE[s]/BOFF
            if p in OPP:
                wj=(ac.wt*spec(ac.T1.to_numpy(),F12[s])).to_numpy(); m=M[p]; w=wj[m.k]*m.w.to_numpy(); lo=150 if p=='AC' else 140; r=(q.open>lo); ns=(q.inn&q.sb&r).sum(); us=(q.off&q.sb&r).sum()*16/450; cs=cos('sb',lo,180)*f; ts=sum(te(k,p,s,'sb',lo,180)[0] for k in ('b12','al','alm1','ale1')); X=max(ns-us-cs-ts,0); eX=np.sqrt(ns+(.2*us)**2); den=w[m.sb&(m.open>lo)].sum(); xsb[p,s]=X/den
                t1=((m.open>100)&(m.open<=lo)&m.sb).to_numpy(); z=q.inn&q.sb&(q.open>100)&(q.open<=lo); print('%d-%d'%TW[s],p,'side band %d-180: %d (unrelated %.1f, cosmic %.1f, two e %.2f); 100-%d: seen %d, expected %.1f'%(lo,ns,us,cs,ts,lo,z.sum(),X/den*w[t1].sum()+(q.off&q.sb&(q.open>100)&(q.open<=lo)).sum()*16/450+cos('sb',100,lo)*f))
            else:
                m=Mn[p]; wj=(nb.wt*spec(nb.T1.to_numpy(),F12[s])).to_numpy(); w=wj[m.k]*m.w.to_numpy(); X=xsb.get(('AC',s),0)*.5*eff[p[0]]*eff[p[1]]/eff['A']/eff['C']; eX=X*.3; den=1.      # births in A, C were simulated: a neighbour pair has 1/4 of the four simulated ones, twice (births in either arm)
            for a,b in zip(E[:-1],E[1:]):
                c=lambda x:(q[x]&q.sig&(q.open>a)&(q.open<=b)).sum(); no=c('off'); u=no*16/450; cz=cos('sig',a,b); k=(m.sig&(m.open>a)&(m.open<=b)).to_numpy(); g=w[k].sum()/den; eg=np.sqrt((np.bincount(m.k[k],w[k])**2).sum())/den if k.any() else 0; t,et=te('b12',p,s,'sig',a,b); t2,e2=te('al',p,s,'sig',a,b); t3,e3=te('alm1',p,s,'sig',a,b); t4,e4=te('ale1',p,s,'sig',a,b)
                O.append(dict(win='%d-%d'%TW[s],pair=p,lo=a,hi=b,data=c('inn') if LOOK else -1,displaced=u,e_displaced=np.hypot(np.sqrt(no)*16/450,.2*u),cosmic=cz*f,e_cosmic=np.sqrt(cz)*f,crossing=X*g,eX=eX/X if X>0 else 0,e_cross_sim=X*eg,b12=t,e_b12=et,al=t2,alpair=t3+t4,e_al=np.sqrt(e2**2+e3**2+e4**2)))
    R_=pd.DataFrame(O); df=float(opt.get('dfac',1.)); R_.loc[R_.pair.str.contains('D')&~R_.pair.isin(OPP),['b12','al','alpair','e_b12','e_al']]*=df; R_['exp']=R_.displaced+R_.cosmic+R_.crossing+R_.b12+R_.al+R_.alpair; return R_
ALC=.5
def toys(R,n=40000,seed=5):
    g=np.random.default_rng(seed); grp=R.groupby(['pair','win'],sort=False).ngroup().to_numpy(); zc=g.normal(size=(n,grp.max()+1))[:,grp]; mm=R.exp.to_numpy()+g.normal(size=(n,1))*NORM*R.b12.to_numpy()+g.normal(size=(n,1))*.4*(R.al+R.alpair).to_numpy()+g.normal(size=(n,1))*ALC*np.where(R.pair.isin(OPP),R.al,0)+zc*(R.eX*R.crossing).to_numpy()+g.normal(size=(n,1))*.10*np.where((R.hi<=150)&R.pair.isin(OPP),R.crossing,0)+g.normal(size=(n,len(R)))*np.sqrt(R.e_displaced**2+R.e_cosmic**2+R.e_cross_sim**2+R.e_b12**2+R.e_al**2).to_numpy(); mm=np.clip(mm,1e-4,None); return mm,g.poisson(mm).astype(float)
def groups(R):
    G={}; nb=~R.pair.isin(OPP)
    for (w,p),q in R.groupby(['win','pair'],sort=False): G[f'{p} {w} ms']=R.index.isin(q.index)
    G['neighbours']=nb.to_numpy(); G['opposite']=~nb.to_numpy(); G['A-C 110-150']=((R.pair=='AC')&(R.lo>=110)&(R.hi<=150)).to_numpy(); G['all']=np.ones(len(R),bool); G['all with B']=R.pair.str.contains('B').to_numpy(); return G
if __name__=='__main__':
    R=run(build()); R.to_csv(f'model3{TAG}.csv',index=False); mm,y=toys(R); m=np.maximum(R.exp.to_numpy(),1e-3); bc=lambda n:2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1e-9)/m),0)); by=bc(y); n=R.data.to_numpy(float); Z=[]; PT=[]
    for k,s in groups(R).items():
        ty=y[:,s].sum(1); cy=by[:,s].sum(1); r=dict(sample=k,bins=s.sum(),expected=m[s].sum(),err=mm[:,s].sum(1).std(),**{c:R[c][s].sum() for c in ('displaced','cosmic','crossing','b12','al','alpair')})
        if LOOK: r.update(data=int(n[s].sum()),p_low=(ty<=n[s].sum()).mean(),p_high=(ty>=n[s].sum()).mean(),chi2=bc(n)[s].sum(),chi2_toy=cy.mean(),p_chi2=(cy>=bc(n)[s].sum()).mean())
        Z.append(r); srt=np.sort(cy); pc=1-np.searchsorted(srt,cy,'left')/len(cy); srt=np.sort(ty); ph=1-np.searchsorted(srt,ty,'left')/len(ty); PT.append((pc,ph))
    Z=pd.DataFrame(Z); pd.set_option('display.width',230); print(Z.round(3).to_string()); Z.to_csv(f'model3_sum{TAG}.csv',index=False)
    if LOOK:
        i=list(groups(R)).index('A-C 110-150'); a=Z.p_chi2[i]; b=Z.p_high[i]; mc=np.min([x[0] for x in PT],0); mh=np.min([x[1] for x in PT],0); L=dict(p_shape=a,p_shape_look=(mc<=a).mean(),p_count=b,p_count_look=(mh<=b).mean(),smallest_shape=Z.p_chi2.min(),smallest_shape_look=(mc<=Z.p_chi2.min()).mean(),smallest_count=Z.p_high.min(),smallest_count_look=(mh<=Z.p_high.min()).mean()); print(L); pd.DataFrame([L]).to_csv(f'look3{TAG}.csv',index=False)
