"""simcap.py -- Geant4 27Al captures at the capsule (sim/al_*): tracked own-arm triggers of A and C (scint_cal edges, 4 seeds) with |px| on the capsule plane, second true tracks, place of birth, folded with the reconstruction efficiency by separation -> simcap.csv, simtrk.parquet"""
import sys,glob,os,numpy as np,pandas as pd; W2='/media/ucla/work/ntof_pass2/'; sys.path[:0]=[W2+'holistic2/geant','/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry']; import truth2 as T2, scint_cal as SC
K=['event','arm']; NS=4; SQ=np.array([0,12,24,40,60,80,120,180,1e4]); TN=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); P=pd.read_parquet(W2+'holistic3/second/sim_pairs.parquet'); w='w_10.9_7'; EFF={}
for a,i in (('A',2),('C',3)): t=TN[TN.arm==i]; m=t.kind=='pair'; h0=np.histogram(t.s[m],SQ,weights=t[w][m])[0]/t[w].sum()*1e5; q=P[(P.arm==a)&(P.kind=='pair')]; EFF[a]=np.histogram(q.s,SQ,weights=q.w)[0]/h0
def load(pat,scale=1.):
    N=0;out=[]
    for f in sorted(glob.glob(pat)):
        b=f[:-13]; n=int(open(b+'_skim.csv').read().split()[-1].split(',')[0]) if os.path.exists(b+'_skim.csv') else int(open(b+'_n.txt').read()); N+=n; A=pd.read_parquet(f); A=A[A.arm>=2]; t=pd.read_parquet(b+'_tracks.parquet'); t=t[t.full&(t.arm>=2)&(t.tu.abs()<.5)&(t.tv.abs()<.5)].copy()
        t['um']=t.u+t.tu*(35.1-t.w); t['vm']=t.v+t.tv*(35.1-t.w); t=t[(t.um.abs()<200)&(t.vm.abs()<200)]; s=np.where(t.arm==2,1.,1.); q=np.where(t.arm==2,-t.gz/t.pz,-t.gz/t.pz); t['x0']=t.gx+q*t.px; t['y0']=t.gy+q*t.py; t['beta']=t.op=='Radioactivation'
        Tr=0.
        for sd in range(NS):
            for i in (2,3): z=A[A.arm==i]; tr=np.asarray(SC.triggers(z[['pL','pR']].to_numpy(float)*scale,z[['g0','g1','g2','g3']].to_numpy(float),'DBAC'[i],np.random.default_rng([int(sd),i,len(out)]))[0]); out.append(('trg',i,sd,n,int(tr.sum()))); e=t.merge(z[tr][K],on=K); e['seed']=sd; e['job']=b; out.append(e)
    T=pd.DataFrame([o[1:] for o in out if isinstance(o,tuple)],columns=['arm','seed','n','trig']); return N,T,pd.concat([o for o in out if not isinstance(o,tuple)],ignore_index=True)
EK=['job','seed','event','arm']
def two(p):
    """the two hardest gated tracks of each event, joined on the event key (29 Dec: before, they were joined by row number and came from different events)"""
    p=p.sort_values('own_p',ascending=False,kind='stable'); p=p.assign(r=p.groupby(EK).cumcount()); a,b=p[p.r==0],p[p.r==1]; q=a.merge(b,on=EK,suffixes=('1','2'),how='outer',validate='one_to_one',indicator=True); assert (q._merge=='both').all() and len(q)==len(p[EK].drop_duplicates()) and (q.own_p1>=q.own_p2).all(); a_=a.set_index(EK).loc[pd.MultiIndex.from_frame(q[EK])]; b_=b.set_index(EK).loc[pd.MultiIndex.from_frame(q[EK])]; assert (a_.index==b_.index).all() and np.allclose(a_.um,q.um1) and np.allclose(b_.um,q.um2)
    q['du']=abs(q.um1-q.um2); q['dv']=abs(q.vm1-q.vm2); q['s']=np.maximum(q.du,q.dv); return q
def summ(N,T,e,lab):
    R=[]
    for a,i in (('A',2),('C',3)):
        x=e[e.arm==i]; tr=T[T.arm==i].trig.sum()/NS; g=x.sort_values('own_p',ascending=False).groupby(['job','seed','event']); f=g.head(1); n=len(f)/NS; k=g.size(); p=x[x.groupby(['job','seed','event']).event.transform('size')>=2].sort_values('own_p',ascending=False); c0=f.x0.median(); pt=((f.x0+15).abs()<40).mean()
        q=two(p); s=q.s; h=np.histogram(s,SQ)[0]; ef=EFF[a]; y=(h*ef).sum()/NS; ev=len(q[['job','event']].drop_duplicates()); R.append(dict(sample=lab,arm=a,N=N,trig=1e5*tr/N,tracked=1e5*n/N,ntrk=n,etr=1e5*n**.5/N,tpt=n/tr if tr else 0,pt=pt,c0=c0,true=100*len(s)/NS/n,true24=100*(s>24).sum()/NS/n,found=100*y/n,npair=ev,efound=100*y/n/max(ev,1)**.5))
    return pd.DataFrame(R)
if __name__=='__main__':
    pd.set_option('display.width',220); print({a:EFF[a].round(2) for a in EFF}); z=[]
    N,T,e=load('sim/al_*_arms.parquet'); e.to_parquet('simtrk.parquet'); z.append(summ(N,T,e,'Al capture'))
    for s in (.85,.95,1.05,1.15): z.append(summ(*load('sim/al_*_arms.parquet',s),f'Al capture, plastic x{s}'))
    N,T,b=load(W2+'holistic3/xs/nosheet/sim/pubd_1_arms.parquet'); b.to_parquet('simb12.parquet'); z.append(summ(N,T,b,'12B published'))
    z=pd.concat(z); z.to_csv('simcap.csv',index=False); print(z.round(3).to_string())
    for a,i in (('A',2),('C',3)):
        x=e[e.arm==i]; f=x.sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); print(a,(f.ov.value_counts(normalize=True).head(8)).round(3).to_dict(), f.op.value_counts(normalize=True).head(5).round(3).to_dict())
