"""lib2.py -- library against the data: capture tracks by time, second tracks per capture event -> lib_tracks.csv, lib_second.csv"""
import numpy as np,pandas as pd,sys; W2='/media/ucla/work/ntof_pass2/'; C4=W2+'holistic4/captrk/'; sys.path.insert(0,W2+'holistic3/room'); import ana; rng=np.random.default_rng(4)
T=pd.read_parquet('lib_truth.parquet'); T=T[T.t_decay_ms<1000].reset_index(drop=True); T['src']=np.where(T.vol.str.startswith('He3'),'capsule','frames'); NP=5e9/ana.npulse(.001,2.); print('pulses in the library %.1f'%NP); T['pt_']=((T.x0+15).abs()<40)
S=lambda q:(q.pt.sum()/NP,(q.pt**2).sum()**.5/NP); P=pd.read_csv(W2+'holistic7/absnum/final_caps.csv').query("case=='turned'").set_index('lo'); A7=pd.read_csv(W2+'holistic7/absnum/arms7.csv').query("sample=='turned'").set_index('arm').tracked; O=[]
PK=pd.read_csv(W2+'holistic8/verify/w/peak_e1.00.csv').query("cls=='par'")
for lo,hi in((3,5),(5,8),(8,10),(10,12),(12,14),(14,16),(16,20),(20,25),(3,16),(12,25)):
    q=T[T.ms.between(lo,hi)]; r=dict(lo=lo,hi=hi)
    for a,i in(('A',2),('C',3)):
        z=q[q.arm==i]; x,e=S(z[z.src=='capsule']); y,f=S(z[z.src!='capsule']); u,_=S(z[(z.src!='capsule')&z.pt_]); r|={f'cap_{a}':x,f'e_{a}':e,f'out_{a}':y,f'eo_{a}':f,f'outpt_{a}':u}
    if lo in P.index and hi<=16 and hi-lo<4 : p=P.al[lo]; r['old']=p*(A7.A+A7.C)*1e-5
    if (lo,hi)==(3,16): r['old']=P.al.sum()*(A7.A+A7.C)*1e-5
    r['new']=r['cap_A']+r['cap_C']; r['e_new']=np.hypot(r['e_A'],r['e_C']); r['new/old']=r['new']/r.get('old',np.nan); r['e_r']=r['e_new']/r.get('old',np.nan); r['share_cap_A']=r['cap_A']/(r['cap_A']+r['out_A']); r['share_cap_C']=r['cap_C']/(r['cap_C']+r['out_C']); O.append(r)
O=pd.DataFrame(O); O.to_csv('lib_tracks.csv',index=False); print(O.round(3).T.to_string())
c=T[T.src=='capsule']; print('place of the capture tracks on the plane: x0 median',c.groupby('arm').x0.median().round(1).to_dict(),'share with |x0+15|<40: capsule',np.average(c.pt_,weights=c.pt).round(3),'outside',np.average(T.pt_[T.src!='capsule'],weights=T.pt[T.src!='capsule']).round(3))
# second tracks
SQ=np.r_[0,12,24,40,60,80,120,180,1e4]; ES=pd.read_csv(C4+'eff_sep.csv'); X=pd.read_csv(C4+'exp_second.csv').query("eff=='own eff'").set_index(['arm','src']); X['near_y']=X.near/X.near_true; OLD=pd.read_parquet(C4+'dig/truth.parquet'); R=[]
E=pd.read_parquet(C4+'dig/events.parquet'); E=E[(E.kind=='pair')&(E.src!='12B')]
for a,i in(('A',2),('C',3)):
    e=E[E.arm==a]; ef=np.array([e.y[(e.s>=SQ[k])&(e.s<SQ[k+1])].mean() for k in range(8)]); 
    for src in('capsule','frames'):
        x=X.loc[(a,src)]; K=103./x.f1
        def ex(t):
            t=t.reset_index(drop=True); tot=t.pt.sum(); v=np.zeros(len(t)); p=(t.kind=='pair').to_numpy(); v[p]=K*ef[np.digitize(t.s[p],SQ)-1]; v[(t.kind=='near').to_numpy()]=100*x.near_y; v+=(x.xray+x['false']); m=np.average(v,weights=t.pt); w=rng.poisson(1,(1000,len(t)))*t.pt.to_numpy(); b=(w@v)/w.sum(1); return m,b.std(),100*t.pt[p].sum()/tot,int(p.sum()),tot
        for lab,t in(('library, all times',T[(T.arm==i)&(T.src==src)]),('library, 8-25 ms',T[(T.arm==i)&(T.src==src)&T.ms.between(8,25)]),('library, 12-25 ms',T[(T.arm==i)&(T.src==src)&T.ms.between(12,25)]),('captrk',OLD[(OLD.arm==i)&(OLD.src==src)])): m,s,tr,n,tot=ex(t); R.append(dict(arm=a,src=src,sample=lab,expected=m,stat=s,true_pair=tr,pairs=n,events=tot))
R=pd.DataFrame(R); print(R.round(2).to_string()); R.to_csv('lib_second_parts.csv',index=False)
D={(8,12):dict(A=(.85,.07),C=(.85,.20)),(12,25):None}; C=pd.read_csv(W2+'holistic9/close2/capt.csv').set_index(['arm','lo','hi']); PF=pd.read_csv(C4+'pairs_final.csv').query("half=='all'").set_index(['arm','lo','hi']); G=R.set_index(['arm','src','sample']); F=[]
for lo,hi in((8,12),(12,25)):
    acc=[]
    for a in'AC':
        q=T[(T.arm==(2 if a=='A' else 3))&T.ms.between(lo,hi)]; shl=q.pt[q.src=='capsule'].sum()/q.pt.sum(); shd=PF.loc[(a,lo,hi),'share']; r=dict(arm=a,lo=lo,hi=hi,share_lib=shl,share_data=shd,old=PF.loc[(a,lo,hi),'exp'],eold=PF.loc[(a,lo,hi),'eexp']); W={}
        for s in('capsule','frames'):
            u,v=[G.loc[(a,s,k)] for k in('library, all times','captrk')]; wt=np.array([u.stat**-2,v.stat**-2]); m=(wt*[u.expected,v.expected]).sum()/wt.sum(); W[s]=(m,max(wt.sum()**-.5,.08*m)); r['pull_'+s]=(u.expected-v.expected)/np.hypot(u.stat,v.stat); W['lib '+s]=(u.expected,u.stat)
        for nm,sh,pre in(('lib_only',shl,'lib '),('comb_datashare',shd,''),('comb_libshare',shl,'')): m=sh*W[pre+'capsule'][0]+(1-sh)*W[pre+'frames'][0]; r[nm]=m; r['e_'+nm]=np.sqrt((sh*W[pre+'capsule'][1])**2+((1-sh)*W[pre+'frames'][1])**2+(.07*m)**2)
        d=D[(8,12)][a] if lo==8 else (C.loc[(a,12,25),'real_time'],np.hypot(C.loc[(a,12,25),'e_real_time'],.2 if a=='C' else .07)); r['data'],r['edata']=d; F.append(r)
    z=pd.DataFrame(F[-2:]); 
    for nm in('old','lib_only','comb_datashare','comb_libshare'): e='eold' if nm=='old' else 'e_'+nm; n,m=z.data.sum(),z[nm].sum(); print(lo,hi,nm,'data/Geant4 %.2f +- %.2f'%(n/m,n/m*np.hypot((z.edata**2).sum()**.5/n,(z[e]**2).sum()**.5/m)))
F=pd.DataFrame(F); F.to_csv('lib_second.csv',index=False); print(F.round(2).T.to_string())
