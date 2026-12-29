"""predict.py [open] -- expected A-C pairs per class and time slice with the corrected crossing sample; crossing term normalised to the side band 30-60 mm, > 150 deg of the same slice (unrelated, cosmic, two-electron parts subtracted). Other terms as pairs3/pose2.py (s12 = 15 mrad). Without `open` no data counts are printed. -> pred.csv, pred_var.csv"""
import sys,os; OPEN='open' in sys.argv; HERE0=os.getcwd(); os.chdir('../pairs3'); src=open('pose2.py').read(); src=src[:src.index('XB=R[')]; exec(src); os.chdir(HERE0); sys.path.insert(0,HERE0)
from wts import weights,flat; import json,pickle
SM=pd.read_parquet('cache/sim.parquet'); cj=json.load(open('cache/clsw.json')); FR=(.62,.265,1-cj['r12']/(cj['r12']+sum(cj['p1']))); R['X']=R['X'].iloc[:0]
class _E(Exception): pass
J0=R['X']; 
def two():      # neighbour and A-C two-electron terms, once
    O=[]; 
    for kk in ('b12','al'):
        j,den,Nd=R[kk]
        for x,y in ('AC','CA'):
            z=j[(j.arm1==ID[x])&(j.arm2==ID[y])].reset_index(drop=True)
            if len(z)==0: continue
            G=geo(z,.015,1 if kk=='al' else 40,x+y); w=(z.h*z.wt).to_numpy()[G['k']]*G['w']/(Nd*den[x]); G['W']=np.stack([w*(SHB if kk=='b12' else SHC)[x,t]*EE(x,t)*K[x,t]*eff[y] for t in range(3)]); O.append(G)
    return O
EVI=pd.factorize(SM.cls+SM.part+SM.f.astype(str)+'_'+SM.event.astype(str))[0]; TW2=two(); AXN=AX0/np.linalg.norm(AX0)
CL=[(n,a,r) for n in ('std','height','doca','hup','hdn') for a in ('reg','abv') for r in ('in','out')]
def masks(G):
    v=G['V']-CAP0; vax=np.linalg.norm(v-(v@AXN)[:,None]*AXN,axis=1); vy=np.abs(v[:,1]); o,do=G['open'],G['doca']; q=dict(std=(do<20)&(vy<45),height=(do<20)&(vy>=45)&(vy<90),doca=(do>=20)&(vy<45),hup=(do<20)&(v[:,1]>=45)&(v[:,1]<90),hdn=(do<20)&(v[:,1]<=-45)&(v[:,1]>-90)); a=dict(reg=(o>129.1)&(o<=164.5),abv=o>164.5); r={'in':vax<20,'out':(vax>=20)&(vax<60)}
    m={c:q[c[0]]&a[c[1]]&r[c[2]] for c in CL}; m['sb']=q['std']&(vax>30)&(vax<60)&(o>150); m['tail']=q['std']&(vax>30)&(vax<60)&(o>100)&(o<=150); return m
T2=[(masks(G),G) for G in TW2]; two_e={c:sum(G['W'][:,m[c]].sum(1) for m,G in T2) for c in T2[0][0]}
sl=lambda z,s:z[z.w==s]; _h=lambda z,c:(z.doca<20)&((z.vy>0) if c[0]=='hup' else (z.vy<0))&cls(z,'height',c[1],c[2])
cl=lambda z,c:(_h(z,c) if c[0] in('hup','hdn') else cls(z,*c)) if c not in ('sb','tail') else (z.doca<20)&(z.vy.abs()<45)&z.vax.between(30,60)&((z.open>150) if c=='sb' else (z.open>100)&(z.open<=150))
B0={c:np.array([(cl(off,c)&(off.w==s)).sum()*16/450+cl(o_,c).sum()*F[s] for s in range(3)]) for c in CL+['sb','tail']}; NSB=np.array([(cl(inn,'sb')&(inn.w==s)).sum() for s in range(3)]); NX2=NSB-B0['sb']-two_e['sb']
KEB=[0,1,2,3,4.5,6,20]
def relE(ke,um,a): r=REL[a]; return r[0][np.clip(np.digitize(ke,KEB)-1,0,5)]*r[1][np.clip(np.digitize(um,UB)-1,0,5)]
def cross1(s=0.,wt=None,rep=8,cut=None,sh=None,seed=1):
    G=geo(SM,s,rep,'AC' if False else None,seed=seed,sh=sh); m=masks(G); out={}; W=np.stack([wt[k] for k in ('8-12','12-26','26-76')])
    if cut is not None: W=W*cut
    w=W[:,G['k']]*G['w']; n=NX2/w[:,m['sb']].sum(1); r={}
    for c in m:
        if c=='sb': continue
        i=m[c]; v=n*w[:,i].sum(1); e=np.array([np.sqrt((np.bincount(EVI[G['k'][i]],w[t][i])**2).sum()) for t in range(3)])*n; r[c]=(v,e)
    return r
def cross(s=0.,wt=None,ns=6,**k):      # mean over ns smearings; error = simulation events and scatter of the smearings
    A=[cross1(s,wt,seed=q+1,**k) for q in range(ns)]; return {c:(np.mean([a[c][0] for a in A],0),np.sqrt(np.mean([a[c][1] for a in A],0)**2+np.var([a[c][0] for a in A],0,ddof=1)/ns)) for c in A[0]}
def phot(kind):
    T=SM['T'].to_numpy(); return dict(flat=np.ones(len(T)),soft=np.clip((7.7-T)/2.1,0,None),hard=(T>5.).astype(float))[kind]
VAR={}
base=dict(fr=FR); W0=weights(SM,**base); VAR['main: flat, carbon, s 0']=cross(0.,W0)
VAR['fitted class shares']=cross(0.,weights(SM,shares=cj['p'],sharesg=cj['p1'],**base)); VAR['births as used, carbon']=cross(0.,weights(SM,height=False,**base)); VAR['s 15 mrad']=cross(.015,W0); VAR['s 25 mrad']=cross(.025,W0)
import wts; _sp=wts.spec
for k in ('soft','hard'): wts.spec=lambda T,f12,k=k:_sp(T,f12)*phot(k); VAR['photon part '+k]=cross(0.,weights(SM,**base))
wts.spec=_sp; VAR['photon share 0 (all 12B)']=cross(0.,weights(SM,fr=(0,0,0)))
um=[]
for i in '12': um.append(np.where(SM['arm'+i]==2,SM['gx'+i]+16.35,-SM['gx'+i]+17.3))
ce=np.ones(len(SM))
for q,i in enumerate('12'): a=SM['arm'+i].to_numpy(); ke=SM['ke'+i].to_numpy(); ce*=np.where(a==2,relE(ke,um[q],'A'),relE(ke,um[q],'C'))
VAR['efficiency by energy and place']=cross(0.,W0,cut=ce)
inbox=(SM.part=='in').to_numpy()*1.; WU={k:SM.w0.to_numpy()*spec(SM['T'].to_numpy(),F12[t]) for t,k in enumerate(('8-12','12-26','26-76'))}; VAR['OLD: aim box, s 43']=cross(.043,WU,cut=inbox); VAR['OLD: aim box, s 0']=cross(0.,WU,cut=inbox)
fn=lambda c:'_'.join(c) if isinstance(c,tuple) else c; O=[]
for nm,r in VAR.items():
    for c in CL+['tail']:
        for lab,ix in (('8-26',[0,1]),('26-76',[2])): O.append(dict(var=nm,cls=fn(c),win=lab,cross=r[c][0][ix].sum(),e_sim=np.sqrt((r[c][1][ix]**2).sum()),other=(B0[c]+two_e[c])[ix].sum(),exp=(r[c][0]+B0[c]+two_e[c])[ix].sum(),norm_rel=np.sqrt((NSB[ix]).sum())/NX2[ix].sum(),data=int(sum((cl(inn,c)&(inn.w==s)).sum() for s in ix)) if OPEN else -1))
O=pd.DataFrame(O); O.to_csv('pred_var.csv' if not OPEN else 'pred_open.csv',index=False); P=O.pivot_table(index='var',columns=['cls','win'],values='exp',sort=False).round(1); pd.set_option('display.width',260); print(P.T.to_string()); q=O[O['var'].str.startswith('main')]; print(q.round(2).drop(columns='var').to_string())
if OPEN:
    pv=lambda n,m,e:(np.random.default_rng(1).poisson(np.clip(np.random.default_rng(2).normal(m,e,200000),1e-3,None))<=n).mean()
    for a,b,k in (('std','reg','in'),('std','abv','in'),('height','reg','in'),('hup','reg','in'),('hdn','reg','in'),('hup','reg','out'),('hdn','reg','out'),('doca','reg','in'),('std','reg','out'),('std','abv','out')):
        z=q[q.cls=='_'.join((a,b,k))]; 
        for lab,y in (('8-26',z[z.win=='8-26']),('26-76',z[z.win=='26-76']),('8-76',z)): m=y.exp.sum(); e=np.hypot(np.sqrt((y.e_sim**2).sum()+((y.cross*y.norm_rel)**2).sum()),.08*y.cross.sum()); n=int(y.data.sum()); print(f'{a}_{b}_{k:4s} {lab:6s} seen {n:4d} expected {m:6.1f} +- {e:4.1f}  p(<=) {pv(n,m,e):.4f}  p(>=) {1-pv(n-1,m,e):.4f}')
print('side band net',NX2.round(1),'two e',two_e['sb'].round(1))
