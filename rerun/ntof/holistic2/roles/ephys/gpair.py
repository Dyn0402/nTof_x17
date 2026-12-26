"""gpair.py -- Geant4 captures: events with a trigger and a track in A or C, true second electron in the same chamber, and those whose two lines (3 mm / 30 mrad smearing) meet in the capsule as in same.py; expectation for the capsule pairs and for all second tracks per slice. -> gpair.csv, same_expect.csv"""
from lib import *; from sept26_prelim_analysis.det_a_intra import _dca
O=[]; rng=np.random.default_rng(2)
for nm,cap in (('lib',(0,0,0,0,0)),('moved',(-12.2,-35.,-5.7,-.082,.097))):
    d=pd.read_parquet(f'cache/g4cap_{nm}.parquet'); d=d[(d.tu.abs()<.5)&(d.tv.abs()<.5)]; w=d.weight if 'weight' in d else 1.; d['w']=w*1.
    d['k']=d.file*10**9+d.event*4+d.arm; t=d[d.trig].sort_values('ke0',ascending=False).drop_duplicates('k'); AX=np.array([cap[3],1,cap[4]]); AX=AX/np.linalg.norm(AX); C=np.array(cap[:3],float)
    j=t.merge(d,on='k',suffixes=('1','2')); j=j[j.track1!=j.track2]; f=lambda p,s:j[[f'{p}{x}0{s}' for x in 'xyz']].to_numpy(float)
    def L(s):
        P=f('g',s); D=f('p',s); D=D/np.linalg.norm(D,axis=1)[:,None]; D=D+rng.normal(size=D.shape)*.03; return P,D/np.linalg.norm(D,axis=1)[:,None]
    P1,D1=L('1'); P2,D2=L('2'); V,dc=_dca(P1,D1,P2,D2); v=V-C; vr=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1)
    def dd(P,D): n=np.cross(D,AX); return abs(((P-C)*n).sum(1))/np.linalg.norm(n,axis=1)
    sep=np.linalg.norm(P1-P2,axis=1); j['cap']=(vr<20)&(dc<30)&(dd(P1,D1)<30)&(dd(P2,D2)<30)&(sep>12)
    for a in 'AC':
        q=t[t.a==a]; z=j[j.a1==a]; e=z[sep[(j.a1==a).to_numpy()]>12].drop_duplicates('k'); cw=q.cap.astype(str).str.contains('wall'); O.append(dict(sample=nm,arm=a,events=len(q),second=100*e.w1.sum()/q.w.sum(),e_second=100*np.sqrt((e.w1**2).sum())/q.w.sum(),cap_pair=100*z.w1[z.cap].sum()/q.w.sum(),e_cap=100*np.sqrt((z.w1[z.cap]**2).sum())/q.w.sum(),n_cap=int(z.cap.sum())))
O=pd.DataFrame(O); O.to_csv('gpair.csv',index=False); print(O.round(3).to_string())
Y=pd.read_csv('origin.csv'); S=pd.read_csv('same.csv'); FT={'A':(15.595,1.401,.751),'C':(11.707,1.329,.738)}; T=29.14; DC=pd.read_csv('dca.csv'); R=[]
# share of 12B among tracked own-trigger events: 12B per pulse / all in-time tracks per pulse, weighted with the recorded events of each class
for a in 'AC':
    late={k:S[(S.arm==a)&(S.lo==25)&(S.cls=='both')&(S.half=='all')&(S.kind==k)].iloc[0] for k in ('all','capsule pair')}
    for lo,hi in ((3,5),(5,8),(8,12),(12,25)):
        y=Y[(Y.arm==a)&(Y.c=='all')&(Y.cls=='par')&(Y.lo>=lo)&(Y.hi<=hi)]; tot=(y.rate*(y.hi-y.lo)).sum(); n12=sum(FT[a])/T*T*(np.exp(-lo/T)-np.exp(-hi/T)); f12=n12/tot; dc=DC[(DC.arm==a)&(DC.lo==max(lo,3))]; fc=(dc.net.iloc[0]/.96/tot if hi<=12 else .02)
        g=O[(O['sample']=='lib')&(O.arm==a)].iloc[0]; sec={'A':1.58,'C':2.41}[a]; res={'A':.57/1.58,'C':.81/2.41}[a]; ext=3.0/6.8
        for k,gv,ge in (('all',sec,.15),('capsule pair',g.cap_pair,g.e_cap)):
            for h in ('all','even','odd'):
                s=S[(S.arm==a)&(S.lo==lo)&(S.cls=='both')&(S.half==h)&(S.kind==k)].iloc[0]; e12=s.events*f12*late[k].frac_pct/100; ec=s.events*fc*gv*res*(1 if k=='all' else .47/res)/100; ex=s.events*(1-f12-fc)*sec*res*ext/100 if k=='all' else 0.
                R.append(dict(arm=a,lo=lo,hi=hi,kind=k,half=h,events=s.events,f12=f12,f_capsule_capture=fc,prompt=s.prompt,random=s.random,net=s.net,e=s.e,exp12B=e12,exp_capture=ec,exp_outside=ex,expected=e12+ec+ex,pull=(s.net-e12-ec-ex)/np.hypot(s.e,.25*(ec+ex)+.05*e12)))
R=pd.DataFrame(R); R.to_csv('same_expect.csv',index=False); print(R.round(2).to_string())
z=R[(R.kind=='capsule pair')&(R.hi<=12)]
for h in ('all','even','odd'):
    q=z[z.half==h]; print(h,'3-12 ms A+C capsule pairs: prompt',q.prompt.sum(),'random %.1f'%q.random.sum(),'net %.1f+-%.1f'%(q.net.sum(),(q.e**2).sum()**.5),'expected 12B %.1f capture %.1f'%(q.exp12B.sum(),q.exp_capture.sum()))
