"""nb4.py [open] [spec] [nogas] [oldsamp] [oldshare] [tag=..] -- neighbour pairs rebuilt. Writes cells: pair, window, ring, angle, height -> nb4{tag}.parquet (expected per simulated smeared pair) ; data only with `open`."""
import sys,os,glob,io,contextlib; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; H5='/media/ucla/work/ntof_pass2/holistic5/pairs3/'; sys.path.insert(0,P2); AR=sys.argv[1:]; sys.argv=['x']; os.chdir(P2)
import numpy as np,pandas as pd,model3 as M3; from model3 import SHB,SHC,EE,K,EFFD,LIVE,BOFF,PAIRS,OPP,TW,ID,NB,X3; import simlib as S
src=open('simlib.py').read(); ns={}; exec(src.replace("(t.tu.abs()<.5)&(t.tv.abs()<.5)","(t.tu.abs()<.75)&(t.tv.abs()<.75)"),ns); readw,twoarm=ns['read'],ns['twoarm']; os.chdir(HERE)
O=lambda k:k in AR; TAG=next((x[4:] for x in AR if x[:4]=='tag='),''); GAS=0. if O('nogas') else .080; XS=float(next((x[2:] for x in AR if x[:2]=='s='),0)); PR=[p for p in PAIRS if p not in OPP]; UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]])
CAPS=dict(A=.956,B=.931,C=.941,D=.929) if not O('oldshare') else {a:SHB[a,2] for a in 'ABCD'}; REP=40 if O('oldsamp') or O('full12') else 8; ARR=1. if O('oldshare') else .966
# digitised efficiency of second electrons by energy and place relative to own-trigger electrons (as nb3)
KE=[0,1,2,3,4.5,6,20]; UB=np.array([-250,-120,-60,0,60,120,250]); REL={}
for a in 'ACD':
    v=pd.read_parquet(f'{H5}dig/ev_{a}{"n" if a=="D" else ""}.parquet'); s=v[v.wmv>12]; own=v[v.tr].found.mean(); ke=np.array([s.found[(s.ke>=x)&(s.ke<y)].mean() for x,y in zip(KE[:-1],KE[1:])]); f0=ke[np.digitize(s.ke,KE)-1]; ub=np.array([s.found[(s.um>=x)&(s.um<y)].sum()/f0[(s.um>=x)&(s.um<y)].sum() for x,y in zip(UB[:-1],UB[1:])]); REL[a]=(ke/own,ub)
def rel(z,y):
    if y not in REL: return np.ones(len(z))
    ke,ub=REL[y]; a={'A':2,'C':3,'D':0}[y]; u=(z[['gx2','gy2','gz2']].to_numpy(float)*UH[z.arm2]).sum(1)+{'A':16.35,'C':17.3,'D':15.5}[y]+z.tu2.to_numpy(float)*(35.1-z.w_lo2.to_numpy(float)); return ke[np.clip(np.digitize(z.ke2,KE)-1,0,5)]*ub[np.clip(np.digitize(u,UB)-1,0,5)]
def smear(j,names,rep,seed=1):
    rng=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[]; ok=np.ones(len(k),bool)
    for q,i in enumerate('12'):
        a=j['arm'+i].to_numpy()[k]; P=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; e=j['ke'+i].to_numpy(float)[k]; z=np.isin(a,(2,3)); w=np.where(z,v[:,2],v[:,0]); T=np.stack([np.where(z,v[:,0],v[:,2])/w,v[:,1]/w],1)
        g=GAS*(e+.511)/(e*(e+1.022)); T=T+S.err(T,names[q],rng,'cos',XS)+rng.standard_t(5,size=T.shape)/1.12*g[:,None]*(1+T**2); ok&=np.abs(T).max(1)<.5; sg=np.where(np.where(z,P[:,2],P[:,0])>0,1.,-1.); d=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1)*sg[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]
    doca,V,c=S.lines(*X); v=V-S.CAP; vax=np.linalg.norm(v-(v@S.AX)[:,None]*S.AX,axis=1); m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150); return pd.DataFrame(dict(k=k[m],open=np.degrees(np.arccos(np.clip(c[m],-1,1))),vax=vax[m],vy=v[m,1],doca=doca[m]))
def model():
    with contextlib.redirect_stdout(io.StringIO()): d0,n0=S.read([X3+'B2_1']); P0=M3.pool(d0,n0)
    share={a:P0['den'][a]/P0['trg'][a] for a in 'ABCD'}; eff={a:min(EFFD[a]*(CAPS[a] if not O('oldshare') else 1)/(.82*share[a]),1.) for a in 'ABCD'}; print('eff',{a:round(v,3) for a,v in eff.items()},'K',K.to_dict() if O('show') else '')
    old=[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*'); new=sorted(f[:-6] for f in glob.glob(HERE+'/sim/u2_*_n.txt')); full=sorted(f[:-6] for f in glob.glob(HERE+'/sim/n12_*_n.txt')); b=old if O('oldsamp') else ([X3+'B2_1']+S.runs('b12_*')+full if O('full12') else new); D,N=readw(b); J=twoarm(D); J['dec']=J.id
    if not O('oldsamp') and not O('full12'): E=np.array([int(open(x+'_ne.txt').read()) for x in b]); r_=(J.id//10**8).to_numpy(); ph=np.array([int(x.split('_')[-2]) for x in b])[r_]; J['dec']=ph*10**8+(J.id%10**8).to_numpy()%E[r_]
    src_=[('b12',J,P0['den'],N,1.)]
    a=sorted(f[:-6] for f in glob.glob(P2+'/sim12/a12_*_n.txt')); d,n=readw(a,seed=3); g=d[(d.tu.abs()<.5)&(d.tv.abs()<.5)]; DA={x:(g.tr&g.trk&(g.arm==i)).sum()/n for x,i in ID.items()}; src_.append(('al',twoarm(d),DA,n,1.))
    for m,w in (('alm1',.5*.27*.00216),('ale1',.5*.27*.0031)): d,n1=readw(S.runs(m+'_*'),seed=4); src_.append((m,twoarm(d),DA,n1,w))
    print('12B decays %.2e'%N); R=[]
    for k,j,den,Nd,wt in src_:
        for u,v in NB:
            z=j[(j.arm1==ID[u])&(j.arm2==ID[v])].reset_index(drop=True)
            if len(z)==0: continue
            for x,y in NB:
                if O('spec') and (x,y)!=(u,v): continue
                p=x+y if x+y in PR else y+x; m=smear(z,x+y,REP); r=rel(z,y)[m.k]*z.h.to_numpy()[m.k]*wt/REP/(Nd*den[u]*(1 if O('spec') else 8)); id_=(z.dec if 'dec' in z else z.id).to_numpy()[m.k]
                for s in range(3):
                    if 'D' in p and s<2: continue
                    f=(CAPS[x]*SHB[x,s]/SHB[x,2] if k=='b12' else SHC[x,s])*EE(x,s)*K[x,s]*eff[y]*ARR
                    if f>0: R.append(m.assign(w=r*f,pair=p,s=s,kind=k,id=id_,ke2=z.ke2.to_numpy()[m.k]))
    return pd.concat(R,ignore_index=True)
def bkg(R): return pd.concat([R,pd.read_parquet('cross_nb.parquet')],ignore_index=True)
if __name__=='__main__':
    R=bkg(model()); R.to_parquet(f'nb4{TAG}.parquet'); T=[]
    for lab,(a,b) in {'0-20':(0,20),'20-60':(20,60),'60-100':(60,100),'100-150':(100,150)}.items():
        q=R[(R.vax>=a)&(R.vax<b)]; e=np.sqrt((q[q.kind=='b12'].groupby('id').w.sum()**2).sum()); T.append(dict(ring=lab,total=q.w.sum(),e_sim=e,**q.groupby('kind').w.sum().to_dict(),**{p:q.w[q.pair==p].sum() for p in PR})); print(lab,'sim pairs contributing',q[q.kind=='b12'].id.nunique())
    print(pd.DataFrame(T).round(2).to_string())
