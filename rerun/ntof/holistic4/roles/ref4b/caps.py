"""caps.py -- own count of capture tracks from the capsule: |px|<40 minus side bands 60-120 mm (no template), per pulse of 7e12 p, A and C; late part = 12B + constant fitted to the SAME estimator at LS-74 ms; chance tracks from triggers of B or D alone.
Variants: chance subtracted or not, late part +-x %, late fit start, class, half. Prediction from captrk's capsflux/simcap (tested in pred.py). -> caps.csv"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/'); RP='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/'; C='../captrk/'; ZM=239.6; T=29.14
E=np.r_[3,4,5,6,8,10,12,14,16,20,25,34,40,47,55,64,74.]; X=(np.exp(-E[:-1]/T)-np.exp(-E[1:]/T))*T; DT=np.diff(E)
LF=pd.read_csv(RP+'r4/cal/live_fraction.csv').query("runs=='82-162'"); EF=pd.read_csv(RP+'r5/cal/early_efficiency.csv')
def look(q,lo,v,t,fill=None):
    i=np.clip(np.searchsorted(q[lo].to_numpy(),t,'right')-1,0,len(q)-1); return q[v].to_numpy()[i]
D=pd.read_csv(C+'den.csv')
d=pd.read_parquet(C+'trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','trig_A','trig_B','trig_C','trig_D','point_like','low_charge','q_total','t_arr_ns']); d=d[(d.arm!='D')&~d.point_like&(d.intensity_e10>50)&(d.ms>=3)&(d.ms<74)]
d['ded']=d.intensity_e10>=600
R={}
for a in 'AC':
    g=d[d.arm==a]; px=g.x_local-ZM*g.tanx; o=g.trig_this_arm; px=px-np.median(px[o&(g.ms>40)]); g=g.assign(px=px.abs()); own=g[o].sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); s=g[~g.trig_A&~g.trig_C&(g.trig_B|g.trig_D)]
    for cl in('ded','par'):
        q=own[own.ded==(cl=='ded')]; z=D[(D.arm==a)&(D.cls==cl)]; P=z.drop_duplicates('odd').protons.sum()/7e12
        def w(t): 
            e=EF[(EF.arm==a)&(EF.cls==cl)]; return 1/look(LF[LF.cls==cl],'lo_ms','live_fraction',t),np.where(t<20,1/look(e,'lo','eff',t),1.)
        def H(m,q=q,wt=None): wl,we=w(q.ms.to_numpy()); W=(wl*we if wt is None else wt)[m]; return np.histogram(q.ms[m],E,weights=W)[0],np.histogram(q.ms[m],E,weights=W**2)[0]
        sg,sb=(q.px<40).to_numpy(),q.px.between(60,120).to_numpy(); n,v=H(sg); b,vb=H(sb); al,_=H(sg|~sg); k=40/60
        # chance tracks per own trigger: late-arriving tracks (240-480 ns, x2.5 to 600 ns) in triggers of B or D alone
        mid=(z.lo+z.hi).to_numpy()/2; sil=np.histogram(mid,E,weights=z.silent)[0]; ownt=np.histogram(mid,E,weights=z.own)[0]; ss=s[(s.ded==(cl=='ded'))&s.t_arr_ns.between(240,480)]
        rp=(np.histogram(ss.ms[ss.px<40],E)[0]-k*np.histogram(ss.ms[ss.px.between(60,120)],E)[0])*2.5/sil; ra=np.histogram(ss.ms,E)[0]*2.5/sil; m2=(E[:-1]+E[1:])/2; wl,we=w(m2); t_=ownt*wl
        # in-time upper value: every track in these triggers within +-600 ns
        su=s[s.ded==(cl=='ded')]; ru=(np.histogram(su.ms[su.px<40],E)[0]-k*np.histogram(su.ms[su.px.between(60,120)],E)[0])/sil
        R[a,cl]=dict(P=P,y=(n-k*b)/P,v=(v+k*k*vb)/P**2,rnd=rp*t_*we*(1-0*al)/P,up=ru*t_*we/P,all=al/P,trig=t_/P,ra=ra)
def res(cls,rnd=0,late=1.,LS=34,arm='AC'):
    out={}
    for a in arm:
        W=sum(R[a,c]['P'] for c in cls); f=lambda k,p=1:sum(R[a,c][k]*(R[a,c]['P']/W)**p for c in cls); y=f('y')-(f('rnd') if rnd==1 else f('up') if rnd==2 else 0); v=f('v',2); u=E[:-1]>=LS; A=np.c_[X,DT]; w=1/v[u]; Ci=np.linalg.inv((A[u].T*w)@A[u]); p=Ci@(A[u].T*w)@y[u]; L=A@p; out[a]=(y-late*L,np.sqrt(v+((A@Ci)*A).sum(1)),L,f('all'),f('trig'))
    return out
if __name__=='__main__':
    CF=pd.read_csv(C+'capsflux.csv'); PK=pd.read_csv(C+'peak.csv').query("cls=='both'"); np.set_printoptions(linewidth=200,precision=3,suppress=True); print('bins',E[:11])
    pr={a:np.array([PK[(PK.arm==a)&(PK.lo>=l)&(PK.hi<=h)].pred.sum() for l,h in zip(E[:-1],E[1:])])*1.16*SG for a,SG in(('A',.945),('C',.931))}
    for a in 'AC':
        for c in('ded','par'): r=R[a,c]; print(a,c,'chance per trigger %',100*r['ra'][:11],'chance capsule tracks/P',r['rnd'][:11],'upper',r['up'][:11])
    O=[]
    for nm,kw in {'base':{},'chance off':dict(rnd=1),'chance upper':dict(rnd=2),'late -1%':dict(rnd=1,late=.99),'late -2%':dict(rnd=1,late=.98),'late -3%':dict(rnd=1,late=.97),'late +1%':dict(rnd=1,late=1.01),'fit 40+':dict(rnd=1,LS=40)}.items():
        for cl in(('ded','par'),('ded',),('par',)):
            q=res(cl,**kw); s=sum(q[a][0] for a in 'AC'); e=np.sqrt(sum(q[a][1]**2 for a in 'AC')); L=sum(q[a][2] for a in 'AC'); p=pr['A']+pr['C']; print(f'{nm:12s} {"+".join(cl):8s} ratio',(s/p)[:10],'+-',(e/p)[:10]); O+= [dict(var=nm,cls='+'.join(cl),lo=E[i],hi=E[i+1],caps=s[i],err=e[i],late=L[i],pred=p[i],ratio=s[i]/p[i],rerr=e[i]/p[i]) for i in range(10)]
    pd.DataFrame(O).to_csv('caps.csv',index=False); q=res(('ded','par'),1); print('late/pred',sum(q[a][2] for a in 'AC')[:10]/p[:10])
