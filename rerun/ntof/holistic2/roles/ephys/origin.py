"""origin.py -- items 1+2: in-time own-arm tracks per nominal pulse (7e12 p) and ms, corrected: (tracks / own-arm trigger of DREAM) x (own-arm triggers of the full pulse trees) / acceptance of the working channels. Classes: capsule (dca < 30 mm), near (30-60), far (> 60).
In time: |t_arr| < 120 ns minus 0.8 x (150-450 ns late), same slice. 12B: exp(-t/29.14 ms) fitted at 35-74 ms after cosmics (constant, beam-off). Geant4 captures at the measured pose. -> origin.csv, g4shape.csv"""
from lib import *; import json,importlib.util as iu
sp=iu.spec_from_file_location('ylib','/media/ucla/work/ntof_pass2/holistic/yields/lib.py'); Y=iu.module_from_spec(sp); sp.loader.exec_module(Y)
E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]; dt=np.diff(E); mid=(E[1:]+E[:-1])/2; ACC=sys.argv[1] if len(sys.argv)>1 else ACCF
FT=pd.read_csv('ftree.csv'); D=den(); d=tracks(['run','arm','cls','ms','point_like','corner_fake','trig_this_arm','dca_source_mm','t_arr_ns','plastic_mv_this_arm','liq_A','liq_C']); d=d[~d.point_like&~d.corner_fake&d.arm.isin(['A','C'])&b(d.trig_this_arm)]; d['i']=np.digitize(d.ms,E)-1
d['c']=np.select([d.dca_source_mm<30,d.dca_source_mm<60],['capsule','near'],'far'); inn=(d.t_arr_ns.abs()<120).to_numpy(); off=d.t_arr_ns.between(150,450).to_numpy(); nb=len(E)-1; R=[]
YL={'A':(.81,.04),'C':(.67,.03)}    # chamber yield late (role trigger, line 8)
T0=29.14; eb=(np.exp(-E[:-1]/T0)-np.exp(-E[1:]/T0))*T0/dt
LATE=E[:-1]>=35
for a in 'AC':
    F=FT[FT.arm==a]
    for cl in ('ded','par'):
        f=F[F.cls==cl].sort_values('lo'); own=D[(D.arm==a)&(D.cls==cl)].groupby('lo').own.sum().to_numpy(); ft=f.full.to_numpy()*7; fe=f.err.to_numpy()*7
        # late: tree statistics are small, use DREAM own / live (they agree) scaled by the mean ratio at 20-74 ms
        sc=F[F.lo.between(20,49)].eval('full*prot').sum()/F[F.lo.between(20,49)].eval('dream*prot').sum(); ft=np.where(f.lo>=12,f.dream*sc*7,ft); fe=np.where(f.lo>=12,.01*ft,fe); ac=np.mean([acc(E[:-1]+f_*dt,[a]*nb,[cl]*nb,ACC) for f_ in (.25,.75)],0)
        for c in ('capsule','near','far','all'):
            m=(d.arm==a)&(d.cls==cl)&((d.c==c)|(c=='all')); m=m.to_numpy(); n=np.bincount(d.i[m&inn],minlength=nb); o=np.bincount(d.i[m&off],minlength=nb); s=n-.8*o; e=np.sqrt(n+.64*o); r=s/own*ft/ac; er=np.where(ac>.03,np.sqrt((e/own*ft/ac)**2+(r*fe/ft)**2),np.nan); r=np.where(ac>.03,r,np.nan)
            for i in range(nb): R.append(dict(arm=a,cls=cl,c=c,lo=E[i],hi=E[i+1],En_meV=1e3*Y.E_of_t(mid[i]),n=n[i],late=o[i],acc=ac[i],rate=r[i],err=er[i]))
R=pd.DataFrame(R); P=R.pivot(index=['arm','c','lo'],columns='cls',values=['rate','err','n']); P['dp']=P.rate.ded/P.rate.par; P['edp']=P.dp*np.hypot(P.err.ded/P.rate.ded,P.err.par/P.rate.par)
for a in 'AC': print(a,'dedicated / parasitic'); print(pd.concat({c:P.loc[(a,c)][['dp','edp']].droplevel(1,axis=1) for c in ('capsule','far','all')},axis=1).loc[:19].round(3).to_string())
P.dp.unstack('c').to_csv('dp.csv'); R.to_csv('origin.csv',index=False)
