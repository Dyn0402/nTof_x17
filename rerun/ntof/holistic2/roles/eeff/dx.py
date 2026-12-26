"""dx.py -- chamber D with the x view alone (dwave/xonly_cand.parquet, live_cm common mode; 37 acquisitions of runs 104 and 145; band |p0 - a - b tan| < 3 sigma fitted by dwave on late even acquisitions).
sig = share of triggers of D with an x track on the band; bg = the same in triggers of A or C without a wall signal of D (random and false tracks); net = (sig - bg)/(1 - bg).
eff = net / net(late), divided by the same ratio for A and C pointing tracks after their own efficiency (fcorr: the particle mix).  -> dx.csv"""
from lib import *
C=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic2/dwave/xonly_cand.parquet'); C=C[C['mode']=='live']; tags=C.tag.unique(); L=[]
for s in SUBS:
    if RUN[s] in (104,145): 
        t=pd.read_parquet(f'cache/t/{s}.parquet',columns=['ev','ms','ded','tag','trig_A','trig_B','trig_C','trig_D','wmv_D','wmv_A']); L.append(t[t.tag.isin(tags)])
T=pd.concat(L); on=C[C.on][['tag','event_id']].drop_duplicates().rename(columns={'event_id':'ev'}); on['on']=True; T=T.merge(on,on=['tag','ev'],how='left'); T['on']=T.on.eq(True); T['odd']=T.tag.str[-3:].astype(int)%2==1; T['oth']=(T.trig_A|T.trig_C)&~T.trig_D&~(T.wmv_D>15)
print('acquisitions',T.tag.nunique(),'D triggers',T.trig_D.sum())
F=pd.read_csv('final_eff.csv') if os.path.exists('final_eff.csv') else None; E=np.r_[1,3,5,8,10,12,14,16,18,20,22,24,26,30.]; O=[]
def one(g):
    n,m=g.trig_D.sum(),g.oth.sum(); f,b=g.on[g.trig_D].mean(),g.on[g.oth].mean(); net=(f-b)/(1-b); return n,f,b,net,np.sqrt(max(f*(1-f),.002)/max(n,1)+max(b*(1-b),.002)/max(m,1))
M=None
if F is not None:
    r=pd.read_csv('ratio.csv'); r=r[(r.sel=='pt')&(r.half=='all')]; M={}
    for a in 'AC':
        z=r[r.arm==a].merge(F[F.arm==a][['lo','eff_par']],on='lo',how='left'); z['eff_par']=z.eff_par.fillna(1.); fc=z.f_par/z.eff_par; late=fc[z.lo>=30].mean(); M[a]=(((z.lo+z.hi)/2).to_numpy(),(fc/late).to_numpy())
for h in ('all','odd'):
    for c in ('both',False,True):
        q=T if h=='all' else T[T.odd]; q=q if c=='both' else q[q.ded==c]; l=one(q[q.ms>30])
        for lo,hi in zip(E[:-1],E[1:]):
            n,f,b,net,e=one(q[(q.ms>=lo)&(q.ms<hi)]); r=dict(half=h,cls={'both':'both',False:'par',True:'ded'}[c],lo=lo,hi=hi,n=n,sig=f,bg=b,net=net,err=e,SB=net/b if b>0 else np.nan)
            if M: mx=[np.interp((lo+hi)/2,*M[a]) for a in 'AC']; r['mix']=np.mean(mx); r['e_mix']=abs(mx[0]-mx[1])/2; r['eff']=net/l[3]/r['mix']; r['e_eff']=r['eff']*np.sqrt((e/max(net,.01))**2+(l[4]/l[3])**2+(r['e_mix']/r['mix'])**2)
            O.append(r)
O=pd.DataFrame(O); O.to_csv('dx.csv',index=False)
if __name__=='__main__': print(O[O.half=='all'].round(3).to_string()); print(O[(O.half=='odd')&(O.cls=='both')].round(3).to_string())
