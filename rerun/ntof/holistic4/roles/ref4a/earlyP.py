"""earlyP.py -- (a) early pair lists: is dt raw tof? width and share inside +-12 ns; (b) early P(wall|plastic 3-8 MeV) data / Geant4 with old and new plastic (and wall) response, windows +-12 and +-40; (c) late P from the same lists, run by run. -> earlyP.csv"""
import os,sys,numpy as np,pandas as pd,uproot
H3='/media/ucla/work/ntof_pass2/holistic3/'; sys.path[:0]=[H3+'room']; import ana; from ntof_calorimetry import scint_cal as S
new=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); wn=pd.read_csv('../spec/wall_new.csv').set_index('grp'); old=S.P; GN=pd.read_csv(H3+'ref3/room2/gains_c.csv').set_index(['per','bar']).H; six=['A1','A2','B2','C1','C2','D1']; g=np.linspace(0,60,12001); AW=dict(A=29.,B=37.,C=40.,D=40.)
def K(p,L): return np.where(L<p.L0,p.k*L,p.k*(p.L0+(L-p.L0)/(1+p.c*np.maximum(L-p.L0,0))))
f={'old':lambda b,L:old.k[b]*L/(1+old.c[b]*L),'new':lambda b,L:K(new.loc[b],L)}; w={'old':old,'new':new}
RL={'none':[224345,224347,224349,224353],'B4C':[224450,224451,224452,224453,224454],'3He':[224456,224457,224462,224464,224467],'prod':[224570]}; RS={'none':[224345],'B4C':[224450],'3He':[224457],'prod':[224570]}; FR={'none':.154,'B4C':.314,'3He':.9}; ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); T0,T1=1.0079,19.95
def load(rs):
    L=[];Q=0
    for r in rs:
        p=f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'
        if os.path.exists(p): z=np.load(p); b=z['bunches']; q=b[:,1]/7e12; Q+=q[q>.1].sum(); P=z['P']; L.append(P[np.isin(P['bunch'],b[q>.1,0])])
    return np.concatenate(L),Q
PL={k:load(v) for k,v in RL.items()}
def pr(P,Q,per,b,md,t0,t1,W,hi=8.):
    q=P[(P['arm']=='ABCD'.index(b[0]))&(P['bar']==int(b[1]))&(P['w1']+P['w2']>=AW[b[0]])&(P['t']>=.9)]; h,x=np.histogram(q['dt'],np.arange(-60,61,2)); c=np.median(q['dt'][np.abs(q['dt']-x[h.argmax()]-1)<6]); q=q[(q['t']>=t0)&(q['t']<t1)]; e=np.interp(q['p'],f[md](b,g*GN[per,b]),g); m=(e>=3)&(e<hi); d=q['dt']-c
    def n(k): return len(np.unique(np.stack([q['bunch'][k].astype(float),np.round(q['p'][k],3),np.round((q['t'][k])*1e3)],1),axis=0))
    return (n(m&(np.abs(d)<W))-n(m&(np.abs(np.abs(d)-150)<50))*W/100)/Q,d[m&(np.abs(d)<60)]
def sg(r,per,b,md,t0,t1,hi=8.):
    z=np.load(H3+f'ref3/room2/r_{r}.npz'); u,v=np.searchsorted(z['TE'],[t0,t1]); return np.diff(np.interp(f[md](b,np.array([3,hi])*GN[per,b]),z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))]))[0]/float(z['Q_'+b[0]]),z['TE'][u],z['TE'][v]
R=[]
for per in('none','B4C','3He'):
    for md in f:
        for W in(12,40):
            a=s=0; ds=[]
            for b in six:
                l,_=pr(*PL['prod'],'prod',b,md,32,79,W); e,d=pr(*PL[per],per,b,md,T0,T1,W); ds.append(d); k=FR[per]*ex(T0,T1)/ex(32,79); a+=e-k*l; ls,u,v=sg(224570,'prod',b,md,32,79); s+=np.mean([sg(r,per,b,md,T0,T1)[0] for r in RS[per]])-FR[per]*ex(T0,T1)/ex(u,v)*ls
            d=np.concatenate(ds); R.append(dict(per=per,resp=md,W=W,P=a/s,rms68=(np.percentile(d,84)-np.percentile(d,16))/2,out12=(np.abs(d)>12).mean()))
R=pd.DataFrame(R); SETS={'none':('nplate','nplate','npn_'),'B4C':('b4n','b4n','b4n_'),'3He':('nplate','nplate','nph_')}; G={}; rng=np.random.default_rng(5)
RW=pd.read_csv(H3+'xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in RW.index: LU[z]=RW.loc[z].to_numpy()
for per,(d,sub,pre) in SETS.items():
    Dd=H3+f'room/eos/{d}/'; J={t:j for t,j in ana.jobs([H3+f'room/condor/{sub}.sub']).items() if t.startswith(pre) and os.path.exists(Dd+t+'_clu.root')}; n={}; X=[]
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items():
        a=uproot.open(Dd+t+'_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z'],library='np'); m=(a['t']>T0*1e6)&(a['t']<T1*1e6)&(a['kind']!=3)&(a['p'].max(1)>1.5); wt=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; X.append(np.c_[a['p'][m],a['arm'][m],a['kind'][m],a['Z'][m],np.full(m.sum(),wt),a['g'][m]])
    X=np.concatenate(X)
    for md in f:
        for wl in('old','new'):
            s=h=v=0
            for b in six:
                q=X[X[:,2]=='DBAC'.index(b[0])]; e=q[:,int(b[1])-1]; wt=q[:,5]*np.where(q[:,3]==1,LU[q[:,4].astype(int),np.minimum((e*2).astype(int),23)],1.)
                for _ in range(6):
                    E=S._pearson(e,rng.normal(size=len(e)),w[md].a[b],w[md].b[b]); m=(E>=3)&(E<8)&(e>0); W=0
                    for i in range(4): gr=f'{b[0]}{i+1}'; t=q[:,6+i]; W=np.maximum(W,np.where(t>0,(wn.k_new[gr] if wl=='new' and gr!='D4' else S.W.k[gr])*S._pearson(t,rng.normal(size=len(t)),wn.a[gr] if wl=='new' else S.W.a[gr],0 if wl=='new' else S.W.b[gr]),0))
                    s+=wt[m].sum()/6; k=m&(W>AW[b[0]]); h+=wt[k].sum()/6; v+=(wt[k]**2).sum()/6
            G[per,md,wl]=(h/s,v**.5/s)
for wl in('old','new'): R['G4_wall_'+wl]=[G[p,m,wl][0] for p,m in zip(R.per,R.resp)]; R['r_wall_'+wl]=R.P/R['G4_wall_'+wl]
R['e_r']=[r*G[p,m,'old'][1]/G[p,m,'old'][0] for p,m,r in zip(R.per,R.resp,R.r_wall_old)]; R.to_csv('earlyP.csv',index=False); print(R.round(3).to_string())
print('late lists, per bar, 3-9 MeV'); 
for r in(224570,224640):
    P,Q=load([r])
    for t0,t1 in((32,79),(45,79)): 
        a=s=0
        for b in [x+y for x in 'ABCD' for y in '12']: ls,u,v=sg(224570,'prod',b,'old',t0,t1,9.); s+=ls; a+=pr(P,Q,'prod',b,'old',u,v,12,9.)[0]
        print('pairs of',r,'over singles of 224570',(t0,t1),round(a/s,3),'pairs per pulse',round(a,3),'Q',round(Q,1))
z=np.load(H3+'ref3/room2/r_224570.npz'); print('Q of singles',float(z['Q_A']))
