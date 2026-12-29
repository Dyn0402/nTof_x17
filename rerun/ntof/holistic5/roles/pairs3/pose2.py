"""pose1.py -- task 1 of the follow-up: response of the pair numbers to a shift of the capsule (births, kinks and scattering of the simulation moved together by delta, selection fixed), to a shift / rotation of one chamber, and to the angle error. Simulation only; data counts (known) are only added in the last block. -> pose1.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); sys.argv=['x','al=12']; os.chdir(P2)
import io,contextlib,simlib,model3 as M; from model3 import *; from lib import load
with contextlib.redirect_stdout(io.StringIO()): R=M.build()
eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}; LL=np.array(list(simlib.L))
NB3=open(HERE+'/nb3.py').read(); TG='n'
_a=NB3[NB3.index("EV={a:"):NB3.index("MODE='old'")].replace('print(a,','(lambda *z:0)(a,'); _b=NB3[NB3.index('def rel('):NB3.index('d=lib.load()')]
exec(_a,globals()); exec(_b,globals()); assert 'rel' in globals()
def geo(j,s,rep,names,seed=1,sh=None,rot=None):
    """vertices of smeared pairs: V, open, doca, index, weight; sh, rot: {arm letter: (h, v)} shift of the chamber [mm] and rotation of its angles [tan]"""
    rng=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[]
    for q,i in enumerate('12'):
        a=j['arm'+i].to_numpy()[k]; nm=LL[a] if names is None else np.full(len(k),names[q]); P=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; z=np.isin(a,(2,3)); w=np.where(z,v[:,2],v[:,0]); T=np.stack([np.where(z,v[:,0],v[:,2])/w,v[:,1]/w],1); e=np.zeros_like(T)
        for l in np.unique(nm): m=nm==l; e[m]=simlib.err(T[m],l,rng,'cos',s)
        for l,r in (rot or {}).items(): e[LL[a]==l]+=np.array(r)
        for l,r in (sh or {}).items(): m=LL[a]==l; P[m]+=np.where(z[m][:,None],np.array([[r[0],r[1],0.]]),np.array([[0.,r[1],r[0]]]))
        T=T+e; sg=np.where(np.where(z,P[:,2],P[:,0])>0,1.,-1.); d=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1)*sg[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]
    doca,V,c=simlib.lines(*X); g=(doca<40)&(np.abs(V[:,1]+35)<130); return dict(V=V[g],open=np.degrees(np.arccos(np.clip(c[g],-1,1))),doca=doca[g],k=k[g],w=np.full(g.sum(),1/rep))
def build(s=.043,s12=.015,sh=None,rot=None):
    """list of (label, slice weight arrays, vertices): crossing, two-electron A-C, neighbours"""
    J=R['X']; ac=J[~J.nbr].reset_index(drop=True); C=geo(ac,s,8,'AC',sh=sh,rot=rot); C['W']=np.stack([(ac.wt*spec(ac.T1.to_numpy(),F12[t])).to_numpy()[C['k']]*C['w'] for t in range(3)]); O=[('X',C)]; NBL=[]
    for p in ['AC']+[p for p in PAIRS if p not in OPP]:
        for kk in ('b12','al'):
            j,den,Nd=R[kk]
            for x,y in (p,p[::-1]):
                src=M.NB if p!='AC' else [(x,y)]
                for u,v in src:
                    z=j[(j.arm1==ID[u])&(j.arm2==ID[v])].reset_index(drop=True)
                    if len(z)==0 or (p=='AC' and kk=='al' and False): continue
                    rl=rel(z,y) if p!='AC' else 1.; G=geo(z,s12,1 if p=='AC' and kk=='al' else 40,x+y,sh=sh,rot=rot); w=(z.h*z.wt*rl).to_numpy()[G['k']]*G['w']/(Nd*den[u]*len(src)); G['W']=np.stack([w*0 if 'D' in p and t<2 else w*(SHB if kk=='b12' else SHC)[x,t]*EE(x,t)*K[x,t]*eff[y] for t in range(3)]); O.append(('AC2' if p=='AC' else 'ND' if 'D' in p else 'N0',G))
    return O
CAP0,AX0=np.array([-12.2,-35.,-5.7]),np.array([-.082,1.,.097])
SCL=1.
def stretchJ(f):
    J=XB; P=[J[[f'g{c}{i}' for c in 'xyz']].to_numpy(float) for i in '12']; V=[J[[f'p{c}{i}' for c in 'xyz']].to_numpy(float) for i in '12']; T=[v[:,:2]/v[:,2:] for v in V]; tb=(T[0]+T[1])/2; k=(T[1]-T[0])*f; a=[P[i][:,:2]-P[i][:,2:]*T[i] for i in (0,1)]; m=(a[0]+a[1])/2; o=(a[1]-a[0])*f; J=J.copy()
    for i,g in ((0,-.5),(1,.5)):
        t=tb+g*k; q=m+g*o+P[i][:,2:]*t; I=str(i+1); ok=(~J.nbr).to_numpy()
        for c,x in (('gx',q[:,0]),('gy',q[:,1]),('px',t[:,0]*V[i][:,2]),('py',t[:,1]*V[i][:,2])): J[c+I]=np.where(ok,x,J[c+I])
    return J
Q0=dict(NB_in=1,NB_out=1)
def evaluate(O,d=(0,0,0),lean=(0,0),nx=None):
    """counts per class, summed over the slices, crossing normalised to the measured side band of each slice (nx). d: the true capsule minus the simulated one [mm]; lean: change of dx/dy, dz/dy about y = -35"""
    r={}; 
    for lab,G in O:
        V=G['V']; y=V[:,1]+35.; U=V+np.array(d)+np.stack([lean[0]*y,0*y,lean[1]*y],1); v=U-CAP0; ax=AX0/np.linalg.norm(AX0); vax=np.linalg.norm(v-(v@ax)[:,None]*ax,axis=1); vy=np.abs(v[:,1]); o=G['open']; do=G['doca']; b=(do<20)&(vy<45); W=G['W']
        if lab in ('ND','N0'):
            for n,c in (('in',b&(vax<20)),('out',b&(vax>=20)&(vax<60))): r[lab+'_'+n]=r.get(lab+'_'+n,0)+W[:,c].sum()
            continue
        nrm=np.ones(3) if lab!='X' else nx/W[:,b&(vax>30)&(vax<60)&(o>150)].sum(1)
        for n,c in (('std',b),('height',(do<20)&(vy>=45)&(vy<90)),('doca',(do>=20)&(vy<45))):
            for an,g in (('reg',(o>129.1)&(o<=164.5)),('abv',o>164.5)):
                for rg,h in (('in',vax<20),('out',(vax>=20)&(vax<60))):
                    t=(W[:,c&g&h].sum(1)*nrm); r[f'{n}_{an}_{rg}']=r.get(f'{n}_{an}_{rg}',0)+t.sum(); 
                    if n=='std' and rg=='in' and an=='reg': r['std_reg_in_early']=r.get('std_reg_in_early',0)+t[:2].sum()
    return r
# measured norm of the crossing term and the backgrounds, from the known samples (all selections fixed)
D=load(); D=D[D.w>=0]; o_=pd.read_parquet('cache/pairs_off.parquet'); o_=o_[o_.pair=='AC']; os.chdir(HERE); ac_=D[D.pair=='AC']; inn=ac_[ac_.inn].drop_duplicates(['run','sub','pid']); off=ac_[ac_.off]; F=LIVE/BOFF
def cls(z,n,an,rg): return {'std':(z.doca<20)&(z.vy.abs()<45),'height':(z.doca<20)&z.vy.abs().between(45,90),'doca':z.doca.between(20,40)&(z.vy.abs()<45)}[n]&((z.open>129.1)&(z.open<=164.5) if an=='reg' else z.open>164.5)&((z.vax<20) if rg=='in' else z.vax.between(20,60))
sbm=lambda z:(z.doca<20)&(z.vy.abs()<45)&z.vax.between(30,60)&(z.open>150)
NX=np.array([(sbm(inn)&(inn.w==s)).sum()-(sbm(off)&(off.w==s)).sum()*16/450-sbm(o_).sum()*F[s] for s in range(3)])
OBS={};BKG={}
for n in ('std','height','doca'):
    for an in ('reg','abv'):
        for rg in ('in','out'): q=f'{n}_{an}_{rg}'; OBS[q]=int(cls(inn,n,an,rg).sum()); BKG[q]=cls(off,n,an,rg).sum()*16/450+cls(o_,n,an,rg).sum()*F.sum()
q='std_reg_in_early'; OBS[q]=int((cls(inn,'std','reg','in')&(inn.w<2)).sum()); BKG[q]=(cls(off,'std','reg','in')&(off.w<2)).sum()*16/450+cls(o_,'std','reg','in').sum()*F[:2].sum()
nb_=D[~D.pair.isin(OPP)&D.base&~(D.pair.str.contains('D')&(D.w<2))]; nb_=nb_.drop_duplicates(['run','sub','pid','inn','off'])
for l,h in (('ND',True),('N0',False)):
    for n,a,b in (('in',0,20),('out',20,60)): z=nb_[(nb_.pair.str.contains('D')==h)&(nb_.vax>=a)&(nb_.vax<b)]; OBS[f'{l}_{n}']=int(z.inn.sum()); BKG[f'{l}_{n}']=z.off.sum()*16/450
KY=['ND_in','ND_out','N0_in','N0_out','std_reg_in','std_reg_in_early','height_reg_in','doca_reg_in','std_abv_in','height_abv_in','doca_abv_in','std_reg_out','height_reg_out','doca_reg_out','std_abv_out','height_abv_out','doca_abv_out']

XB=R['X']; T=[]
def add(nm,O,**k): r=evaluate(O,nx=NX,**k); T.append(dict(case=nm,**{q:r[q]+BKG[q] for q in KY}))
P=dict(d=(1.5,-.7,.7))
O=build(); add('model of 18:52 (s 43)',O); add('+ measured pose',O,**P); add('+ pose 2 sigma worst',O,d=(1.5-2.2,-.7-1.2,.7-2.2))
for f in (1.15,1.25,1.35): R['X']=stretchJ(f); O=build(s=0.); add(f'scattering x {f}, s 0',O); 
R['X']=stretchJ(1.25); O=build(s=0.); add('x 1.25, s 0, measured pose',O,**P); R['X']=XB
T.append(dict(case='DATA',**{q:OBS[q] for q in KY})); T.append(dict(case='of which background',**{q:BKG[q] for q in KY})); T=pd.DataFrame(T); T.to_csv('pose2.csv',index=False); print(T.round(1).set_index('case').T.to_string())
