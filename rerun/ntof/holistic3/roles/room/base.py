"""base.py -- corrected comparison: soft (1-1.75), hard (3-7 MeV), P(wall | plastic > 3 MeV), triggers at the hardware edges of production in MeV. -> base_data.csv, base_mc.csv
Data singles: ref3's histograms and gains (room2/r_*.npz, gains_c.csv), escale's curves, no factor 1.2. Data pairs: early's pair lists (+-12 ns around the peak, side bands at +-60 ns subtracted), same energy scale, wall edge 29/37/40/40 mV. 12B and constant part from production 32-79 ms.
Geant4: escale's resolution for plastics and walls, xs's weights per element and deposit. Bars B1 and D2 without target are excluded from pairs (35 mV cut lies above 3 MeV); 'P6' uses the same six bars for every target."""
import sys,os,glob,numpy as np,pandas as pd; HERE='/media/ucla/work/ntof_pass2/holistic3/room/'; os.chdir(HERE); sys.path[:0]=[HERE,'/media/ucla/work/ntof_pass2/holistic2/escale']; import ll; from ll import mv,inv,smear,BARS; import ana
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); WL=pd.read_csv(ll.H+'tables/wall.csv').set_index('grp'); GN=pd.read_csv('../ref3/room2/gains_c.csv').set_index(['per','bar']).H; SC=float(os.environ.get('SC',1.)); XS=int(os.environ.get('XSW',1))
T0,T1=float(os.environ.get('T0',1.0079)),float(os.environ.get('T1',19.95)); TAG=('' if SC==1. and XS else f'_{SC}_{XS}')+(f'_t{T0:g}-{T1:g}' if T1!=19.95 or T0>1.01 else '')
PER=dict(none=([224345,224347,224349,224353],[224345],.154),B4C=([224450,224451,224452,224453,224454],[224450],.314),**{'3He':([224456,224457,224462,224464,224467],[224457],.9),'prod':([224570,224640],[224570],1.)}); AW=dict(A=29.,B=37.,C=40.,D=40.); PT=dict(A=120.,B=142.,C=160.,D=137.)
T0,T1=float(os.environ.get('T0',1.0079)),float(os.environ.get('T1',19.95)); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); L0,L1=32.,79.; fl=ex(T0,T1)/ex(L0,L1); six=['A1','A2','B2','C1','C2','D1']; g=lambda per,b:GN[per,b]*SC; eg={b:inv(PT[b[0]],GN['prod',b]*P.k[b]*SC,P.c[b]*GN['prod',b]) for b in BARS}
if __name__=='__main__':
    print('hardware edges [MeV]',{b:round(v,2) for b,v in eg.items()}); D='/media/ucla/work/ntof_pass2/holistic/early/d/'
    def sing(per,b,lo,hi,t0,t1):
        n=q=0
        for r in PER[per][1]:
            z=np.load(f'../ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']; u,v=np.searchsorted(TE,[t0,t1]); n+=np.diff(np.interp(mv(np.array([lo,hi]),g(per,b)*P.k[b],P.c[b]*GN[per,b]),AE,np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))]))[0]; q+=float(z['Q_'+b[0]])
        return n/q,n/q/q
    PL={}
    for per,(rs,_,_) in PER.items():
        L=[];Q=0
        for r in rs:
            f=f'{D}e_{r}.npz'
            if not os.path.exists(f): continue
            z=np.load(f); b=z['bunches']; q=b[:,1]/7e12; Q+=q[q>.1].sum(); p=z['P']; L.append(p[np.isin(p['bunch'],b[q>.1,0])])
        PL[per]=(np.concatenate(L),Q)
    def pairs(per,b,t0,t1):
        """counts per pulse: bar pulses of 3-8 MeV with a wall pulse, and trigger counts; peak minus side bands"""
        p,Q=PL[per]; q=p[(p['arm']=='ABCD'.index(b[0]))&(p['bar']==int(b[1]))&(p['w1']+p['w2']>=AW[b[0]])]; h,x=np.histogram(q['dt'][(q['t']>2)],np.arange(-100,101,2)); c=x[h.argmax()]+1; q0=q['dt'][(q['t']>2)&(np.abs(q['dt']-c)<8)]; c=np.median(q0); q=q[(q['t']>=t0)&(q['t']<t1)]; e=inv(q['p'],g(per,b)*P.k[b],P.c[b]*GN[per,b]); o=[]
        for s in(0,60,-60):
            k=np.abs(q['dt']-c-s)<12; key=np.stack([q['bunch'][k],np.round(q['t'][k]*1e4),q['p'][k]],1); _,i=np.unique(key,axis=0,return_index=True); E=e[k][i]; o.append([((E>3)&(E<8)).sum(),(E>eg[b]).sum()])
        o=np.array(o,float); return (o[0]-(o[1]+o[2])/2)/Q,o[0]/Q/Q,(o[1]+o[2])/2/Q
    R=[]
    for per in PER:
        for b in BARS:
            F=PER[per][2]*fl; r=dict(per=per,bar=b)
            for n,(lo,hi) in dict(soft=(1,1.75),hard=(3,7),s3=(3,8),se=(eg[b],30.)).items(): v,e=sing(per,b,lo,hi,T0,T1); r[n]=v-F*sing('prod',b,lo,hi,L0,L1)[0]; r['v_'+n]=e
            a,e,c=pairs(per,b,T0,T1); l,_,_=pairs('prod',b,L0,L1); r.update(p3=a[0]-F*l[0],trig=a[1]-F*l[1],v_p3=e[0],v_trig=e[1],acc=c[1],cut=35/(g(per,b)*P.k[b])); R.append(r)
    R=pd.DataFrame(R); R.to_csv(f'base_data{TAG}.csv',index=False); print(R[R.per=='none'].round(2).to_string())
    W=pd.read_csv('../xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
    for z in W.index: LU[z]=W.loc[z].to_numpy()
    H=lambda n:('eos/mains2','condor/mains2.sub',n); M={'none sheet':('eos/july','condor/july.sub','jn_'),'none':('eos/nplate','condor/nplate.sub','npn_'),'3He sheet':('eos/wrap','condor/wrap.sub','w20_'),'3He':('eos/nplate','condor/nplate.sub','nph_'),'B4C sheet':('eos/var2','condor/var2.sub','b4h_'),'B4C':('eos/b4n','condor/b4n.sub','b4n_'),'3He sheet 0.9mm':('eos/main','condor/main.sub','he_'),'edge none lead':H('rn_no_ins'),'edge none nolead':H('rn_no_nopb'),'edge 3He lead':H('rn_he_ins')}
    rng=np.random.default_rng(6); O=[]
    for s,(d_,sub,pre) in M.items():
        J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{d_}/{t}_clu.root')}; n={}; X=[]
        if not J: print(s,'no files'); continue
        for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
        for t,j in J.items():
            a=ana.uproot.open(f'{d_}/{t}_clu.root')['clu'].arrays(['p','g','arm','t','kind','Z','ntr'],library='np'); w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]; X.append(np.c_[a['p'],a['g'],a['arm'],a['t']/1e6,a['kind'],a['Z'],a['ntr'],np.full(len(a['t']),w)])
        X=np.concatenate(X); X=X[(X[:,7]>T0)&(X[:,7]<T1)&(X[:,8]!=3)]; NR=8; val={}
        for r_ in range(NR):
            e=np.zeros((len(X),2)); G_=np.zeros((len(X),4)); wt=np.zeros((len(X),2)); tr=np.zeros((len(X),2),bool); wall=np.zeros(len(X),bool)
            for arm,A in enumerate('DBAC'):
                k=X[:,6]==arm; m=k.sum()
                for i in range(4): gr=f'{A}{i+1}'; G_[k,i]=np.where(X[k,2+i]>1e-3,smear(np.maximum(X[k,2+i],1e-3),rng.normal(size=m),WL.a[gr],WL.b[gr]),0)*WL.k[gr]
                wall[k]=G_[k].max(1)>AW[A]
                for i in(0,1):
                    b=f'{A}{i+1}'; e[k,i]=np.where(X[k,i]>1e-3,smear(np.maximum(X[k,i],1e-3),rng.normal(size=m),P.a[b],P.b[b]),0); tr[k,i]=e[k,i]>eg[b]
                    wt[k,i]=X[k,11]*(np.where(X[k,8]==1,LU[X[k,9].astype(int),np.minimum((X[k,i]*2).astype(int),23)],1.) if XS else 1.)
            for arm,A in enumerate('DBAC'):
                k=X[:,6]==arm
                for i in(0,1):
                    E=e[k,i]; w=wt[k,i]; W_=wall[k]
                    for q,m in dict(soft=(E>1)&(E<1.75),hard=(E>3)&(E<7),s3=(E>3)&(E<8),p3=(E>3)&(E<8)&W_,se=tr[k,i],trig=tr[k,i]&W_,trk=tr[k,i]&W_&(X[k,10]>0)).items(): v=val.setdefault((f'{A}{i+1}',q),np.zeros(2)); v+=[(w*m).sum()/NR,(w*w*m).sum()/NR]
        for b in BARS: O.append(dict(set=s,bar=b,jobs=len(J),decades=len(n),**{q:val[b,q][0] for q in('soft','hard','s3','p3','se','trig','trk')},**{'v_'+q:val[b,q][1] for q in('soft','hard','s3','p3','se','trig','trk')}))
    pd.DataFrame(O).to_csv(f'base_mc{TAG}.csv',index=False)
R=pd.read_csv(f'base_data{TAG}.csv'); O=pd.read_csv(f'base_mc{TAG}.csv')
def summ(d,key):
    o=[]
    for s,q in d.groupby(key,sort=False):
        x=q[q.bar.isin(six)]; r=dict(set=s,**({'jobs':q.jobs.iloc[0]} if 'jobs' in q else {})); 
        for c in('soft','hard'): r[c]=q[c].sum(); r['e_'+c]=q['v_'+c].sum()**.5
        for l,y in(('8',q),('6',x)): r['P'+l]=y.p3.sum()/y.s3.sum(); r['eP'+l]=y.v_p3.sum()**.5/y.s3.sum(); r['trig'+l]=y.trig.sum(); r['et'+l]=y.v_trig.sum()**.5
        if 'trk' in q: r['trk/trig']=q.trk.sum()/q.trig.sum(); r['e_tt']=q.v_trk.sum()**.5/q.trig.sum()
        if 'acc' in q: r['acc']=q.acc.sum()
        o.append(r)
    return pd.DataFrame(o)
pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print('DATA (for none P8 and trig8 are not valid)'); print(summ(R,'per').round(3).to_string(index=False)); print('GEANT4'); print(summ(O,'set').round(3).to_string(index=False))
