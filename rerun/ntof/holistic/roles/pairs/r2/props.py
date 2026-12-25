"""r2/props.py -- Q2: properties of the late prompt pairs (own arm, |dtb| < 120 ns, random part taken from 240 <= |dtb| < 480 ns; the random density is twice as high below 120 ns because early randoms fold back) against digitised 12B with the SAME time cut (r2/digi_*.parquet) and its two sources of weight."""
from fit import *; import a5,json
from data_t import tb_of
def simtb(a):
    d=pd.read_parquet(f'r2/digi_{a}.parquet'); R=[]
    for f,e,ev,js in d[['file','eventID','event_id','cand']].itertuples(index=False):
        for c in json.loads(js): R.append(dict(file=f,eventID=e,**{k:c.get(k) for k in('plane','track_id','t0','q_profile','ftst','p0')}))
    R=pd.DataFrame(R); R=R[R.track_id>=0]; k={x:i for i,x in enumerate(dict.fromkeys(zip(R.file,R.eventID)))}; R['event_id']=[k[x] for x in zip(R.file,R.eventID)]; t=tb_of(R,a); x=R[R.plane=='x'].drop_duplicates(['event_id','track_id'])[['event_id','track_id','p0']].rename(columns=dict(p0='p0x')); inv={i:x for x,i in k.items()}; t=t.merge(x,on=['event_id','track_id']); t['file']=[inv[i][0] for i in t.event_id]; t['eventID']=[inv[i][1] for i in t.event_id]; return t
def simpairs(a,timed=True):
    X=a5.X; x=X[(X.arm==a)&(X.dist<10)].copy(); x['u']=199.4-x.p0x; x['v']=x.p0y-199.4; x['tu']=x.u-x.tx*239.6; x['dca']=abs(x.tu-16.1)/np.sqrt(1+x.tx**2); g=x.groupby(['file','eventID']); den=sum(a5.st[k]/a5.T*x[x.file==k].groupby('eventID').ngroups/a5.NEV[k] for k in a5.st); x['w']=x.file.map({k:a5.st[k]/a5.T/a5.NEV[k]/den*1e5 for k in a5.st}); x=x[(g.match.transform('nunique')==2)&(g.match.transform('size')==2)]
    if timed: t=simtb(a); t['k']=t.p0x.round(3); x['k']=x.p0x.round(3); n0=len(x); x=x.merge(t[['file','eventID','k','tb']],on=['file','eventID','k'],how='left'); print(a,'sim legs',n0,'timed',x.tb.notna().sum())
    else: x['tb']=0.
    x=x.sort_values('q',ascending=False); g=x.groupby(['file','eventID']); p=g.agg(w=('w','first'),q1=('q','first'),q2=('q','last'),t1=('tb','first'),t2=('tb','last'),x1=('u','first'),x2=('u','last'),y1=('v','first'),y2=('v','last'),d1=('dca','first'),d2=('dca','last'),n=('q','size')).reset_index(); p=p[p.n==2]; p['dt']=p.t2-p.t1; p['r']=p.q2/p.q1; p['sep']=np.maximum(abs(p.x1-p.x2),abs(p.y1-p.y2)); return p
def add(p): p['dn']=np.minimum(p.d1,p.d2); p['df']=np.maximum(p.d1,p.d2); return p
RH={'A':16.8*2.4,'C':10.3*2.4}      # random pairs per 1e5 below 120 ns, from the silent arms (rand2.py)
V=dict(r=[0,.1,.25,.5,.75,1.01],q2=[0,1500,3000,5000,9000,1e9],q1=[0,4000,8000,16000,1e9],sep=[0,24,50,100,200,400],dn=[0,10,20,40,80,400],df=[0,20,40,80,150,400])
if __name__=='__main__':
    tm=len(sys.argv)<2; O=[]
    for a in 'AC':
        s=add(simpairs(a,tm)); s=s[abs(s.dt)<120]; q=add(pB[(pB.arm==a)&(pB.b>=6)].copy()); N=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum(); on,off=q[abs(q.dt)<120],q[abs(q.dt).between(240,480)]; k=1e5/N
        T=len(on)*k-RH[a]; sT=s.w.sum(); print('=====',a,'data prompt-window %.0f +- %.0f  sim %.0f +- %.0f per 1e5, ratio %.2f +- %.2f'%(T,(len(on)+len(off))**.5*k,sT,(s.w**2).sum()**.5,T/sT,T/sT*(s.w**2).sum()**.5/sT))
        for v,e in V.items():
            h=np.histogram(on[v],e)[0]; b=np.histogram(off[v],e)[0]; b=b*RH[a]/(len(off)*k); D=(h-b)*k; eD=np.sqrt(h+b)*k; Q=np.histogram(s[v],e,weights=s.w)[0]; eQ=np.sqrt(np.histogram(s[v],e,weights=s.w**2)[0])
            for i in range(len(h)): O.append(dict(arm=a,var=v,lo=e[i],hi=e[i+1],data=D[i],ed=eD[i],random=b[i]*k,sim=Q[i],es=eQ[i],ratio=D[i]/max(Q[i],1e-9),er=np.hypot(eD[i],eQ[i]*D[i]/max(Q[i],1e-9))/max(Q[i],1e-9)))
    O=pd.DataFrame(O); print(O.round(2).to_string()); O.to_csv('r2/props.csv',index=False)
