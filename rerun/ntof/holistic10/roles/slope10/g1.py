"""Geant4 capsule pairs (holistic6/neigh r2, turned; pairs weights by efficiency ignored inside an arm): second electron with wall group; own smear (muon residuals of the arm + gas scattering); same table columns as the data -> g4s.parquet"""
from tab import *; import os,glob,sys
P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; H=os.getcwd(); os.chdir(P2); sys.path.insert(0,P2); import simlib as S,scint_cal_snap as SC; os.chdir(H)
src=open(P2+'/simlib.py').read().replace("(t.tu.abs()<.5)&(t.tv.abs()<.5)","(t.tu.abs()<1.)&(t.tv.abs()<1.)").replace("wall=w.max(1)>WY","wall=w.max(1)>WY,g=w.argmax(1),wmv=w.max(1)"); ns={}; os.chdir(P2); exec(src,ns); os.chdir(H)
bs=sorted(f[:-6] for f in glob.glob('../../holistic6/neigh/sim/r2_*_n.txt')); D,N=ns['read'](bs); j=ns['twoarm'](D); j=j[~(j.arm1+j.arm2).isin([1,5])&(j.arm2!=1)&(j[['tu1','tv1']].abs().max(axis=1)<.5)].reset_index(drop=True); print('decays %.2e pairs %d'%(N,len(j)))
LT=np.array(list('DBAC')); rng=np.random.default_rng(5); REP=6; k=np.tile(np.arange(len(j)),REP); q=j.iloc[k].reset_index(drop=True)
O=pd.DataFrame(dict(arm1=LT[q.arm1],arm2=LT[q.arm2],g2=q.g2,mv2=q.wmv2,ke2=q.ke2,w=q.h/REP))
for i in '12':
    a=O['arm'+i].to_numpy(); n,l=nl(a); r=np.arange(len(q)); P=V(q,'g',i) if 'g_x1' in q else q[[f'g{c}{i}' for c in 'xyz']].to_numpy(float); v=q[[f'p{c}{i}' for c in 'xyz']].to_numpy(float); s=np.sign(P[r,n]); T=np.stack([v[r,l],v[:,1]],1)/np.abs(v[r,n])[:,None]; s_dir=np.sign(v[r,n])*s
    e=np.zeros_like(T)
    for x in 'ABCD': m=a==x; e[m]=S.err(T[m],x,rng,'cos',0.)
    E=q['ke'+i].to_numpy(float); g=.08*(E+.511)/(E*(E+1.022)); Tm=T+e+rng.standard_t(5,size=T.shape)/1.12*g[:,None]*(1+T**2)
    DW=224.-np.abs(P[r,n]); M=P.copy(); M[r,l]+=T[:,0]*DW; M[:,1]+=T[:,1]*DW; M[r,n]=s*224.   # to the middle of the gap with the true slope
    for nm,TT in (('t',Tm),('T',T)):
        dd=np.zeros_like(P); dd[r,n]=s; dd[r,l]=TT[:,0]; dd[:,1]=TT[:,1]; dd/=np.linalg.norm(dd,axis=1)[:,None]; PP=M+15*dd/np.abs(dd[r,n])[:,None]; z=slopes(PP,dd,a)
        for c in ('ul','uh','tl','th','cl','ch','dn'): O[('' if nm=='t' else 'true_')+c+i]=z[c]
        if nm=='t': O['c'+i],O['h'+i]=miss(PP,dd); O[[f'P{c}{i}' for c in 'xyz']]=PP; O[[f'D{c}{i}' for c in 'xyz']]=dd
    O['back'+i]=s_dir<0
O=O[(O[['tl1','th1','tl2','th2']].abs().max(axis=1)<.5)].reset_index(drop=True); X=[O[[f'{c}{x}{i}' for x in 'xyz']].to_numpy(float) for i in '12' for c in 'PD']; O['doca'],O['vax'],O['vy']=lines(*X)
for i in '12': O['ru'+i]=O['tl'+i]-O['cl'+i]; O['rh'+i]=O['th'+i]-O['ch'+i]
O.to_parquet('g4s.parquet'); print(len(O),O.w.sum())
k=(O.c1.abs()<20)&(O.h1.abs()<60)&(O.cl2.abs()<.45)&(O.ch2.abs()<.45); x=O[k]; L=107.4
for a in 'ACD':
    y=x[(x.arm2==a)&(x.true_tl2-x.cl2).abs().lt(.08)]; u=y.ul2+L*y.tl2; sg=np.sign(np.corrcoef(u,y.g2)[0,1]); b=min((((np.clip(np.floor((sg*u-o+225)/100),0,3)!=y.g2).mean(),o) for o in range(-40,41,2))); print(a,'sign',sg,'offset',b)
