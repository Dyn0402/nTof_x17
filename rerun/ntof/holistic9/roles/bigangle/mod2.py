"""mod2.py TAG [noleak] -- neigh's model, second arm A, C, D replaced by the digitised response: every true slope, accepted or not, measured slope from the nearest digitised electrons (slopes, energy). Trigger arm as neigh. -> mod2_TAG.parquet (no cuts on doca, height, vertex)"""
import sys,os; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; H5D='/media/ucla/work/ntof_pass2/holistic5/pairs3/dig/'; sys.path.insert(0,N6); os.chdir(N6); ARG=sys.argv[1:]; sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; from scipy.spatial import cKDTree; os.chdir(HOME); g=M.__dict__
g['readw']=None; ns2={}; exec(open(P2+'/simlib.py').read().replace("(t.tu.abs()<.5)&(t.tv.abs()<.5)","(t.tu.abs()<20)"),ns2) if os.chdir(P2) is None else 0; os.chdir(HOME); g['readw'],g['twoarm']=ns2['read'],ns2['twoarm']
NOL='noleak' in ARG; LIB={}; ER=float(next((x[3:] for x in ARG if x[:3]=='er='),.010))
F=lambda tu,tv,ke:np.c_[np.minimum(np.abs(tu),3)**.7,np.minimum(np.abs(tv),3)**.7,.35*np.log(np.clip(ke,.3,20))]
for a in 'ACD':
    v=pd.read_parquet(f'{H5D}ev_{a}{"n" if a=="D" else ""}.parquet'); own=v[v.tr].found.mean(); v=v[v.wmv>12]; v1=pd.DataFrame(dict(tu=v.tu,tv=v.tv,ke=v.ke,acc=v.found,eu=v.ex*np.sign(v.tu),ev=v.ey*np.sign(v.tv)))
    q=pd.read_parquet(f'dig/ev_{a}.parquet'); q['eu']=(q.mu-q.tu)*np.sign(q.tu); q['ev']=(q.mv-q.tv)*np.sign(q.tv); q=q[q[['tu','tv']].abs().max(axis=1)>=.5]; l=pd.concat([v1,q[['tu','tv','ke','acc','eu','ev']]],ignore_index=True); LIB[a]=(l.acc.to_numpy(float),l.eu.to_numpy(float),l.ev.to_numpy(float),cKDTree(F(l.tu,l.tv,l.ke)),own)
def smear(j,names,rep,seed=1):
    rng=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[]; ok=np.ones(len(k),bool); wt=np.ones(len(k)); PL=[]
    for q,i in enumerate('12'):
        a=j['arm'+i].to_numpy()[k]; P=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; e=j['ke'+i].to_numpy(float)[k]; z=np.isin(a,(2,3)); w=np.where(z,v[:,2],v[:,0]); T=np.stack([np.where(z,v[:,0],v[:,2])/w,v[:,1]/w],1); t0=np.abs(T).max(1); nm=names[q]
        if q==1 and nm in LIB:
            A,EU,EV,tr,own=LIB[nm]; _,ix=tr.query(F(T[:,0],T[:,1],e),k=8); ix=ix[np.arange(len(k)),rng.integers(0,8,len(k))]; ub=REL[nm][1]; sg_=np.where(T<0,-1.,1.); wt=A[ix]/own; r2=j.assign(ke2=20.); wt=wt*(rel(r2,nm)/REL[nm][0][-1])[k]; T=T+np.nan_to_num(np.stack([EU[ix],EV[ix]],1))*sg_+rng.normal(size=T.shape)*ER; ok&=(wt>0); 
            if NOL: ok&=t0<.5
        else: gg=GAS*(e+.511)/(e*(e+1.022)); ok&=t0<.75; T=T+S.err(np.clip(T,-1,1),nm,rng,'cos',XS)+rng.standard_t(5,size=T.shape)/1.12*gg[:,None]*(1+T**2)
        # place at the strips from the true line, then the measured slope through it
        n=np.where(z,2,0); r=np.arange(len(k)); NR=np.array([239.1,-239.1,239.6,-239.6])[a]; lam=(NR-P[r,n])/v[r,n]; P=P+lam[:,None]*v if q==1 else P
        ok&=np.abs(T).max(1)<.5; sg=np.where(np.where(z,P[:,2],P[:,0])>0,1.,-1.); d=np.stack([np.where(z,T[:,0],1.),T[:,1],np.where(z,1.,T[:,0])],1)*sg[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]; PL.append(np.abs(P[r,2-n])<205); PL.append(np.abs(P[:,1])<205)
    ok&=PL[2]&PL[3]; X=[x[ok] for x in X]; doca,V,c=S.lines(*X); v=V-S.CAP; vax=np.linalg.norm(v-(v@S.AX)[:,None]*S.AX,axis=1); kk=k[ok]; return pd.DataFrame(dict(k=kk,open=np.degrees(np.arccos(np.clip(c,-1,1))),vax=vax,vy=v[:,1],doca=doca,wt2=wt[ok],t2=np.abs(j[['tu2','tv2']].to_numpy()[kk]).max(1)))
g['smear']=smear; q=inspect.getsource(M.model).replace("HERE+'/sim","'"+N6+"/sim").replace("r=rel(z,y)[m.k]*","r=(m.wt2.to_numpy() if y in 'ACD' else rel(z,y)[m.k])*").replace("m.assign(w=r*f,pair=p","m.assign(w=r*f,t=x,pair=p,o=y"); exec(q,g)
if __name__=='__main__':
    R=g['model'](); R=R[R.doca<300]; R.to_parquet(f'mod2_{ARG[0]}.parquet'); b=(R.doca<20)&(R.vy.abs()<45); print(ARG,'total',R.w.sum(),'rings',[round(R.w[b&(R.vax>=x)&(R.vax<y)].sum(),1) for x,y in ((0,20),(20,60),(60,100),(100,150),(150,350))])
