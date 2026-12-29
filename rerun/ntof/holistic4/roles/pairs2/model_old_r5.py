"""model_new.py -- model.py with the 12B sample of 26 December (b12new.py) at the beam place $PLACE; the only change. model.py: background of the two-chamber pairs in time slices and opening-angle bins: displaced tracks (same slice) + cosmics (beam off, live time) + crossing electrons (side band x Geant4 ratio, smearing of cross.py) + two electrons of one 12B decay (Geant4 at the measured pose, normalised to the tracked own triggers). Two electrons of one CAPTURE are not in the model: the Geant4 capture samples have too few triggers.
-> model.csv (bins), model_sum.csv, fig_two_chambers.png"""
from lib import *; from cross import g4,smear,LIVE,BOFF; from pairs import lines,CAP,AX; import json,glob,sys,os
SM=float(sys.argv[1]) if len(sys.argv)>1 else .055; CAN=dict(AC=(100,181,10),BD=(100,181,10)); EO=np.arange(100,181,10.); EN=np.arange(30,141,10.); edges=lambda p:EO if p in OPP else EN
EDGE=dict(A=2.99,B=2.03,C=2.25,D=2.46); AR=dict(A=2,B=1,C=3,D=0); SX=dict(A=.030,C=.035,D=.040,B=.070); SY=dict(A=.030,C=.035,D=.040,B=.095); WY=.12e6      # wall 12 mV = 0.12 MeV (scint_cal)
F12=[.15,.62,.96]                                                    # share of 12B among tracked own triggers per slice (yields; the rest are captures)
# --- data counts of tracked own triggers
N=pd.concat([pd.read_csv(f) for f in glob.glob('cache/n/*.csv')]); N=N[N.run>=84]; N['s']=N.w.map({0:0,1:1,2:1,3:2,4:2}); K=N[N.trg==N.arm.map(dict(A=0,B=1,C=2,D=3))].groupby(['arm','s']).n.sum()
# track per own trigger in the data (tables/before_after.csv, clean)
T=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/tables/before_after.csv'); T['s']=np.select([T.lo_ms<12,T.lo_ms<26],[0,1],2); q=T.assign(t=T.own_triggers_new*T.tracked_per_own_new).groupby(['arm','s'])[['t','own_triggers_new']].sum(); EFFD=q.t/q.own_triggers_new
PLACE=os.environ.get('PLACE','10.9_7')
def simb12():
    d=pd.read_parquet('cache/simnew_b12.parquet',columns=['event','arm','ke','gx','gy','gz','px','py','pz','plas_max','wall_max','file','w_'+PLACE]).rename(columns={**{f'{k}{q}':f'{k}{q}0' for k in 'gp' for q in 'xyz'},'w_'+PLACE:'wb'}); d['plas_bar_eV']=d.plas_max.fillna(0)*1e6; d['wall_bar_eV']=d.wall_max.fillna(0)*1e6
    d['id']=d.file*10**7+d.event; d['a']=d.arm.map({v:k for k,v in AR.items()}); d['tr']=(d.plas_bar_eV/1e6>d.a.map(EDGE))&(d.wall_bar_eV>.31e6); return d,d[d.tr].groupby('a').wb.sum()
B12,N12=simb12()
def ordered(X,Y,rep=20):
    """12B decays with the trigger and a track in arm x and a track with a wall signal in arm y, with the angle errors of X and Y: weight = probability per tracked own trigger. Neighbours: mean of the eight ordered neighbour pairs (the set-up is close to four-fold symmetric), which gives 8 times more events."""
    src=[(X,Y)] if X+Y in ('AC','CA','BD','DB') else [(x,y) for x in 'ABCD' for y in 'ABCD' if x!=y and x+y not in ('AC','CA','BD','DB')]; O=[]
    rng=np.random.default_rng(3)
    for x,y in src:
        j=B12[(B12.a==x)&B12.tr].merge(B12[(B12.a==y)&(B12.wall_bar_eV>WY)],on='id',suffixes=('1','2'))
        if len(j)==0: continue
        k=np.tile(np.arange(len(j)),rep); G=lambda i:j[[f'g{q}0{i}' for q in 'xyz']].to_numpy(float)[k]
        def D(i,a,A):
            v=j[[f'p{q}0{i}' for q in 'xyz']].to_numpy(float)[k]; v/=np.linalg.norm(v,axis=1)[:,None]; h=2 if a in 'BD' else 0; v[:,h]+=rng.normal(size=len(k))*SX[A]; v[:,1]+=rng.normal(size=len(k))*SY[A]; v/=np.linalg.norm(v,axis=1)[:,None]; g=G(i); return v*np.sign(g[:,0]*v[:,0]+g[:,2]*v[:,2])[:,None]
        doca,V,c=lines(G('1'),D('1',x,X),G('2'),D('2',y,Y)); v=V-CAP; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); b=(doca<20)&(abs(v[:,1])<45); O.append(pd.DataFrame(dict(open=np.degrees(np.arccos(np.clip(c,-1,1))),sig=b&(vax<20),sb=b&(vax>30)&(vax<60),w=j.wb1.to_numpy()[k]*np.where(j.tr2.to_numpy()[k],.5,1.)/rep/N12[x]/len(src),id=j.id.to_numpy()[k]+('ABCD'.index(x)*4+'ABCD'.index(y))*10**12)))
    return pd.concat(O)
SIM={p+q:ordered(p,q) for p in 'ABCD' for q in 'ABCD' if p!=q}
def efftrack(a,s):
    """probability that a crossing electron of arm a becomes a good track: data tracks per own trigger / simulated share of own triggers with a track, 12B; triggers made outside the capsule (18 %, far) have no track"""
    return min(EFFD[a,2]/(.82*SHARE[a]),1.)
SHARE=dict(A=.91/.957,B=.87/.957,C=.89/.957,D=.93/.957)   # simulated 12B own triggers with a track (geant arms_caps, parts), and 95.7 % of the late own-trigger tracks come from the capsule (far)
if __name__=='__main__':
    d=load(); d=d[(d.w>=0)].drop_duplicates(['run','sub','pid','inn','off']); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; ob=(o.doca<20)&(o.vy.abs()<45); o['sig']=ob&(o.vax<20); o['sb']=ob&o.vax.between(30,60)
    J=g4('[wp][al]?.parquet'); op,gs,gb,gw,gk=smear(J,SM); R=[]; print('cosmics per 1e3 s, signal',o.sig.sum()/BOFF*1e3,'eff',{a:round(efftrack(a,2),2) for a in 'ABCD'},'data tracked own triggers',K.unstack().to_dict())
    ns0=gw[gb].sum(); es=lambda m:np.sqrt((np.bincount(gk[m],gw[m])**2).sum()) if m.any() else 0.
    for s in range(3):
        for p in PAIRS:
            if 'D' in p and s<2: continue
            q=d[(d.w==s)&(d.pair==p)]; E=edges(p); reg={}
            def twoe(kind,r):                                        # two electrons of one 12B decay
                t=e2=0.
                for x,y in (p,p[::-1]):
                    z=SIM[x+y]; z=z[z[kind]]; z=z if r is None else z[(z.open>r[0])&(z.open<=r[1])]; c=F12[s]*K[x,s]*efftrack(y,s); t+=c*z.w.sum(); e2+=c*c*(z.groupby('id').w.sum()**2).sum()
                return t,np.sqrt(e2)
            nsb=(q.inn&q.sb).sum(); usb=(q.off&q.sb).sum()*16/450; csb=o.sb.sum()/BOFF*LIVE[s]*(1. if p=='AC' else 0.); tsb,_=twoe('sb',None); X=max(nsb-usb-csb-tsb,0.) if p in OPP else 0.; eX=np.sqrt(nsb+(.2*usb)**2) if p in OPP else 0.
            for a,b in zip(E[:-1],E[1:]):
                c=lambda m,k:(q[m]&q[k]&(q.open>a)&(q.open<=b)).sum(); n=c('inn','sig'); no=c('off','sig'); u=no*16/450; eu=np.hypot(np.sqrt(no)*16/450,.2*u); cz=(o.sig&(o.open>a)&(o.open<=b)).sum(); cs=cz/BOFF*LIVE[s] if p=='AC' else 0.; ec=np.sqrt(cz)/BOFF*LIVE[s] if p=='AC' else 0.
                m=gs&(op>a)&(op<=b); r=gw[m].sum()/ns0; er=es(m)/ns0; x=X*r; ex=np.hypot(eX*r,X*er); t,et=twoe('sig',(a,b)); R.append(dict(win='%d-%d'%TW[s],pair=p,lo=a,hi=b,data=n,displaced=u,e_displaced=eu,cosmic=cs,e_cosmic=ec,crossing=x,e_crossing=ex,two_e=t,e_two_e=np.hypot(et,.25*t)))
            print('%d-%d'%TW[s],p,'side band: data',nsb,'displaced %.1f cosmic %.1f two electrons %.1f'%(usb,csb,tsb),'signal all data',(q.inn&q.sig).sum())
    R=pd.DataFrame(R); R['exp']=R.displaced+R.cosmic+R.crossing+R.two_e; R['e_exp']=np.sqrt(R.e_displaced**2+R.e_cosmic**2+R.e_crossing**2+R.e_two_e**2); R.to_csv(f'model_new_{PLACE}.csv',index=False)
    from scipy.stats import poisson
    Z=[]; g=np.random.default_rng(1)
    def add(nm,q):
        # Poisson likelihood ratio (Baker-Cousins) with its distribution from toys (background error included bin by bin)
        n,m,e=q.data.to_numpy(float),np.maximum(q.exp.to_numpy(),1e-3),q.e_exp.to_numpy(); bc=lambda n,m:2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1e-9)/m),0)).sum(-1); t=bc(n,m); mm=np.clip(m+g.normal(size=(20000,len(m)))*e,1e-3,None); tt=bc(g.poisson(mm).astype(float),m); Z.append(dict(sample=nm,bins=len(q),data=int(n.sum()),expected=m.sum(),err=np.sqrt((e**2).sum()),displaced=q.displaced.sum(),cosmic=q.cosmic.sum(),crossing=q.crossing.sum(),two_e=q.two_e.sum(),chi2=t,chi2_toy_mean=tt.mean(),p=(tt>=t).mean()))
    for (w,p),q in R.groupby(['win','pair'],sort=False): add(f'{p} {w} ms',q)
    add('neighbours, all',R[~R.pair.isin(OPP)]); add('opposite, all',R[R.pair.isin(OPP)]); add('AC 109-150 (110-150), all',R[(R.pair=='AC')&(R.lo>=110)&(R.hi<=150)]); add('all',R); add('all with B',R[R.pair.str.contains('B')]); Z=pd.DataFrame(Z); print(Z.round(2).to_string()); Z.to_csv(f'model_sum_new_{PLACE}.csv',index=False)
