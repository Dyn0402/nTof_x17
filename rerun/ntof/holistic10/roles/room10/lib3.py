"""lib3.py -- (1) early tracks that do not point at the capsule: data (verify/w/rates.csv, parasitic, class off) against the library (set-up only) and ROOM1231 (with hall, beam edge); (2) pairs of electrons in two chambers from captures, library against captrk/pairs2's sample sim12 (2e8 Al captures in the capsule) -> lib_off.csv, lib_pairs.csv"""
import os,sys,glob,numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/room10/'; W2='/media/ucla/work/ntof_pass2/'
T=pd.read_parquet(ME+'lib_truth.parquet'); T=T[T.t_decay_ms<1000]; NP=968.6; T['on']=(T.x0+15).abs()<40; D=pd.read_csv(W2+'holistic8/verify/w/rates.csv').query("half=='all' and cls=='par'"); import ana10 as A; O=[]
REC=dict(A=.895,C=.842); C=[]
for s in('3He','E_3He'):
    x=A.load('new',s); ms=x['t']/1e6+72.2985*19.5/np.sqrt(x['E0'])*1e-3*(19.66/19.5-1); C.append((x,ms))
def room(i,lo,hi,off):
    v=n=k_=0
    for x,ms in C:
        r=np.random.default_rng(3)
        for b in(0,1):
            a='DBAC'[i]; m=(x['arm']==i)&(x['kind']!=3)&(ms>lo)&(ms<hi)&(x['ntr']>0)&((np.abs(x['dca'])<40)!=off); q=np.flatnonzero(m)
            if len(q)==0: continue
            tr=np.asarray(A.sc.triggers(x['p'][q].astype(float),x['g'][q].astype(float),a,r,period='prod')[0]) if b==0 else None
            if b==0: v+=x['w'][q][tr].sum(); n+=(x['w'][q][tr]**2).sum(); k_+=int(tr.sum())
    return v,n**.5,k_
for i,a in((2,'A'),(3,'C')):
    for lo,hi in((3,5),(5,8),(8,12),(12,16)):
        r=dict(arm=a,lo=lo,hi=hi)
        for nm,f in(('off',True),('pt',False)):
            d=D[(D.arm==a)&(D.sel==nm)&(D.lo>=lo)&(D.hi<=hi)]; r['data_'+nm]=(d.cap*(d.hi-d.lo)).sum(); r['e_'+nm]=np.sqrt(((d.ecap*(d.hi-d.lo))**2).sum())
            q=T[(T.arm==i)&T.ms.between(lo,hi)&(T.on!=f)]; r['lib_'+nm]=REC[a]*q.pt.sum()/NP; r['elib_'+nm]=REC[a]*(q.pt**2).sum()**.5/NP
            v,e,k=room(i,lo,hi,f); r['room_'+nm],r['eroom_'+nm],r['nroom_'+nm]=REC[a]*v,REC[a]*e,k
        O.append(r)
O=pd.DataFrame(O); O.to_csv(ME+'lib_off.csv',index=False); print(O.round(3).T.to_string())
os.chdir(W2+'holistic4/pairs2'); sys.path.insert(0,os.getcwd()); import simlib as S
CAPN=np.array([-14.61,-35.,-9.63]); L='DBAC'; R=[]
def cnt(b,lab,cap,N0=None,vol=None):
    d,n=S.read(b,seed=3); j=S.twoarm(d)
    if vol is not None: j['v']=[vol[k] for k in zip(j.run1,j.event1)]
    m=S.smear(j,'cos',0.,rep=100,cap=cap); j['pr']=[''.join(sorted(L[a]+L[b_])) for a,b_ in zip(j.arm1,j.arm2)]; j['sig_']=np.bincount(m.k[m.sig],m.w[m.sig],minlength=len(j)); return d,j,n
bl=sorted(f[:-6] for f in glob.glob(ME+'libred/*_n.txt')); V={}
import pyarrow
for i,b in enumerate(bl):
    e=pd.read_parquet(b+'_events.parquet',columns=['event','vol','t_decay_ms']); V.update({(i,ev):('late' if t>1000 else 'capsule' if v.startswith('He3') else 'out') for ev,v,t in zip(e.event,e.vol,e.t_decay_ms)})
d,j,n=cnt(bl,'lib',CAPN,vol=V); d['v']=[V[k] for k in zip(d.run,d.event)]; j=j[j.v!='late']
tt=d[d.tr&d.trk&(d.v!='late')]; print('library tracked triggers per pulse by arm and source'); print((tt.groupby(['v','arm']).size().unstack()/NP).round(3).to_string())
print('ordered pairs in the library (weight h)'); print(j.groupby(['v','pr']).agg(n=('h','size'),w=('h','sum'),sig=('sig_',lambda x:(x*j.h[x.index]).sum())).round(2).to_string())
s12=sorted(f[:-6] for f in glob.glob('sim12/a12_*_n.txt')); d2,j2,n2=cnt(s12,'sim12',S.CAP); t2=d2[d2.tr&d2.trk]; print('sim12: captures %.2e, tracked triggers per 1e5 %s'%(n2,(1e5*t2.groupby('arm').size()/n2).round(1).to_dict()))
g=lambda x:x.groupby('pr').agg(n=('h','size'),w=('h','sum'),sig=('sig_',lambda y:(y*x.h[y.index]).sum())); a=g(j2)
# scale sim12 by tracked triggers (A+C) of the capsule captures: library capsule / sim12
f=tt[(tt.v=='capsule')&tt.arm.isin([2,3])].shape[0]/t2[t2.arm.isin([2,3])].shape[0]; print('scale',f,'-> captures in the library %.2e'%(f*n2)); a['exp_lib_capsule']=a.w*f; a['exp_sig']=a.sig*f; l=g(j[j.v=='capsule']); o=g(j[j.v=='out']); a['lib_capsule']=l.n; a['w_capsule']=l.w; a['lib_out']=o.n; a['w_out']=o.w; a['sig_capsule']=l.sig; a['sig_out']=o.sig; a=a.fillna(0); a.to_csv(ME+'lib_pairs.csv'); print(a.round(2).to_string())
nb=a.drop(['AC','BD'],errors='ignore').sum(); op=a.reindex(['AC','BD']).fillna(0).sum(); print('neighbours',nb.round(1).to_dict()); print('opposite',op.round(1).to_dict())
E=pd.concat([pd.Series({k:0 for k in()})]); ev=pd.concat([pd.read_parquet(ME+'libred/'+os.path.basename(b)+'_events.parquet',columns=['event']).assign(run=i) for i,b in enumerate(bl[:0])]) if 0 else None
