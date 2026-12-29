"""nth.py -- captrk/simcap.summ pairs the first and second track of an event by row number after groupby.nth: are they from the same event?  Then the Geant4 second-track share with the right pairs, same EFF(separation). -> nth.csv"""
import os,sys,numpy as np,pandas as pd; os.chdir('../captrk'); sys.path.insert(0,'.'); import simcap as C; out='../ref4b/'; R=[]
FR=C.load('sim/off_*_arms.parquet')[2]; print('pandas',pd.__version__)
B=[]
for lab,e in(('capsule',pd.read_parquet('simtrk.parquet')),('frames',FR),('12B',pd.read_parquet('simb12.parquet'))):
    for a,i in(('A',2),('C',3)):
        x=e[e.arm==i]; n=x.groupby(['job','seed','event']).ngroups; p=x[x.groupby(['job','seed','event']).event.transform('size')>=2].sort_values('own_p',ascending=False); gg=p.groupby(['job','seed','event']); q1,q2=gg.nth(0).reset_index(drop=True),gg.nth(1).reset_index(drop=True); same=((q1.event==q2.event)&(q1.job==q2.job)&(q1.seed==q2.seed)).mean()
        sw=np.maximum(abs(q1.um-q2.um),abs(q1.vm-q2.vm)); k=['job','seed','event']; m=q1.merge(q2,on=k); s=np.maximum(abs(m.um_x-m.um_y),abs(m.vm_x-m.vm_y)); ef=C.EFF[a]; f=lambda s,w=None:100*(np.histogram(s,C.SQ,weights=w)[0]*ef).sum()/n
        # error: Poisson weights per Geant4 event (4 trigger seeds share events)
        u,inv=np.unique((m.job+m.event.astype(str)).to_numpy(),return_inverse=True); bs=np.array([f(s,np.random.default_rng(j).poisson(1,len(u))[inv]) for j in range(200)]); R.append(dict(sample=lab,arm=a,n=n,same_event=same,pairs=100*len(m)/n,gt24_captrk=100*(sw>24).sum()/n,gt24=100*(s>24).sum()/n,found_captrk=f(sw),found=f(s),e=bs.std()))
R=pd.DataFrame(R); R.to_csv(out+'nth.csv',index=False); print(R.round(3).to_string()); print({a:C.EFF[a].round(2) for a in C.EFF},C.SQ)
V=pd.read_csv('paircap.csv').query("half=='all' and sel=='all' and cls=='both'"); F=pd.read_csv('pairs_final.csv').query("half=='all'"); G=R.set_index(['sample','arm']); O=[]
for r in F.itertuples():
    ex=r.share*G.found['capsule',r.arm]+(1-r.share)*G.found['frames',r.arm]; ee=np.hypot(np.hypot(r.share*G.e['capsule',r.arm],(1-r.share)*G.e['frames',r.arm]),.07*ex); O.append(dict(arm=r.arm,lo=r.lo,hi=r.hi,data=r.data,err=r.err,exp_captrk=r.exp,exp=ex,eexp=ee,ratio_captrk=r.ratio,ratio=r.data/ex,er=r.data/ex*np.hypot(r.err/r.data,ee/ex),cal=G.found['12B',r.arm]/r.late))
O=pd.DataFrame(O); O.to_csv(out+'pairs_corrected.csv',index=False); print(O.round(3).to_string())
for lo,hi in((8,10),(8,12),(12,25),(8,25)):
    z=O[(O.lo==lo)&(O.hi==hi)]; w=1/z.er**2
    for c in('ratio','ratio_captrk'): print(lo,hi,c,'%.2f +- %.2f'%((z[c]*w).sum()/w.sum(),w.sum()**-.5),end=' | ')
    y=z.ratio*z.cal; print('scaled to the late 12B pairs %.2f'%((y*w).sum()/w.sum()))
