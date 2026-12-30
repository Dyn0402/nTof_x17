"""bd.py -- crossing term of neighbour pairs with births in ALL counters: A, C from ref5c's plain ions, B, D from sim/bd_*, chambers of all arms; normalised to the A-C side band. No symmetry factor. -> bd.parquet"""
import sys,os,glob; HOME6=os.getcwd(); sys.argv=['x','spec']; sys.path.insert(0,'../neigh'); os.chdir('../neigh'); import nb4 as M; from nb4 import *; import inspect; os.chdir(HOME6); s=inspect.getsource(M.smear).replace("(vax<150)","(vax<350)").replace("doca=doca[m]))","doca=doca[m],c1=DC(X[0],X[1])[m],c2=DC(X[2],X[3])[m]))")
def DC(P,D): n=np.cross(D,S.AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-S.CAP)*n).sum(1)
M.DC=DC; exec(s,M.__dict__); smear=M.smear; F=dict(plastic=85985,wall=38871,liquid=139281,lsvessel=53675); FB=dict(plastic=86296,wall=39409,liquid=140025,lsvessel=54576,chamber=39242); CW=dict(plastic=1.,wall=.25/.452,liquid=2.164/1.62,lsvessel=.827/.624,chamber=1.); NX=np.array([61.9,213.8,275.9]); eff=dict(A=.91,B=.13,C=.79,D=.57); Lt=np.array(list(S.L)); H5='/media/ucla/work/ntof_pass2/holistic5/ref5c/sim/ion_'; O=[];SB=0;V=0; RB=[0,20,60,100,150,200,250,350]
for src,cl_ in [('AC',c) for c in F]+[('BD',c) for c in FB]:
    b=sorted(f[:-6] for f in glob.glob((H5+cl_ if src=='AC' else f'sim/bd_{cl_}')+'_*_n.txt'))
    if not b: print('missing',src,cl_); continue
    d,N=readw(b); j=twoarm(d); j['w']=j.h*(F if src=='AC' else FB)[cl_]*CW[cl_]/N; s=j.arm1+j.arm2; op=(s==5)&(j.arm1>1); bd=s==1; z=S.smear(j[op].reset_index(drop=True),'cos',0.,rep=20) if op.any() else None
    if z is not None: w=j[op].w.to_numpy()[z.k]*z.w; k=z.sb&(z.open>150); SB+=w[k].sum(); V+=(w[k].groupby(z.k[k]).sum()**2).sum()
    n=j[~op&~bd].reset_index(drop=True); print(src,cl_,'births %.1e'%N,'opposite A-C',int(op.sum()),'B-D',int(bd.sum()),'neighbour',len(n))
    for (a,b_),g in n.groupby(['arm1','arm2']):
        g=g.reset_index(drop=True); m=smear(g,Lt[a]+Lt[b_],40); m['w']=g.w.to_numpy()[m.k]/40; m['id']=src+cl_+g.id.astype(str).to_numpy()[m.k]; O.append(m.assign(t=Lt[a],pair=min(Lt[a],Lt[b_])+max(Lt[a],Lt[b_]),src=src,cls=cl_,ke2=g.ke2.to_numpy()[m.k]))
R=pd.concat(O,ignore_index=True); print('side band weight',SB,'+-',V**.5); R['w']*=[eff[p[0]]*eff[p[1]]/eff['A']/eff['C']*(NX[2] if 'D' in p else NX.sum())/SB for p in R.pair]; R['r']=pd.cut(R.vax,RB,right=False).astype(str); R.to_parquet('bd.parquet'); pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
o=[str(x) for x in pd.IntervalIndex.from_breaks(RB,closed='left')]; T=lambda k:R.groupby([k,'r']).w.sum().unstack().reindex(columns=o).fillna(0).round(2); print(T('src')); print(R.assign(sc=R.src+' '+R.cls).pipe(lambda R:R.groupby(['sc','r']).w.sum().unstack().reindex(columns=o)).fillna(0).round(2)); print(T('pair'))
print('all',R.groupby('r').w.sum().reindex(o).round(2).to_dict()); print('err',(R.groupby(['r','id']).w.sum()**2).groupby('r').sum().pow(.5).reindex(o).round(2).to_dict())
