"""hard.py -- absolute check of the track rate: tracks from the capsule with > E0 MeV in the plastic are 12B only (captures end at 7.7 MeV). Rate / (12B extrapolated from 35-74 ms) = efficiency relative to late, all losses included. Then the capture part again with this efficiency. Uses the weights of dca.py. -> hard.csv, ratio_final.csv"""
src=open('dca.py').read().split("eb=lambda")[0]; exec(src)
eb=lambda lo,hi:np.exp(-lo/T)-np.exp(-hi/T); p=d.pred_plastic.map({'L':1,'R':2}); En=np.full(len(d),np.nan)
for a in 'AC':
    for k in (1,2): m=((d.arm==a)&(p==k)).to_numpy(); En[m]=S.plastic_MeV(d.plastic_mv_this_arm[m],f'{a}{k}')[0]
d['En']=En; R=[]; HS=[(3,5),(5,8),(8,12),(12,20)]; print({a:round((d.En[(d.arm==a)&(d.ms>35)&(d.dca_source_mm<30)]>8).mean(),3) for a in 'AC'})
for a in 'AC':
    for E0 in (8.0,8.5,9.):
        q=d[(d.arm==a)&(d.dca_source_mm<30)&(d.En>E0)&(d.En<14)]; FB=[(20,24),(24,28),(28,32),(32,37),(37,44),(44,52),(52,62),(62,74)]; YY=[]; EE=[]
        for l_,h_ in FB: zz=q[(q.ms>=l_)&(q.ms<h_)]; ww=wt(zz,a,40); YY.append(ww.sum()); EE.append(np.sqrt((ww**2).sum()))
        YY,EE=np.array(YY),np.array(EE); M=np.array([[eb(l_,h_),h_-l_] for l_,h_ in FB])/EE[:,None]; xx,*_=np.linalg.lstsq(M,YY/EE,rcond=None); CV=np.linalg.inv(M.T@M)
        if E0==8.5: print(a,E0,'12B %.4f const %.5f chi2 %.1f/6'%(*xx,((YY/EE-M@xx)**2).sum()))
        for lo,hi in HS:
            for c in ('ded','par','comb'):
                z=q[(q.ms>=lo)&(q.ms<hi)]; 
                if c=='comb': w=wt(z,a,lo)
                else: z=z[z.cls==c]; w=z.w.to_numpy()
                n=w.sum(); e=np.sqrt((w**2).sum()); bb=np.array([eb(lo,hi),hi-lo]); x=xx[0]*bb[0]; n-=xx[1]*bb[1]; R.append(dict(arm=a,E0=E0,lo=lo,hi=hi,cls=c,n=len(z),eff=n/x,err=np.hypot(e/x,n/x*np.sqrt(CV[0,0])/xx[0])))
R=pd.DataFrame(R); R.to_csv('hard.csv',index=False); print(R[R.cls=='comb'].pivot(index=['arm','lo'],columns='E0',values=['eff','err','n']).round(3).to_string()); print(R[(R.E0==8.5)&(R.cls!='comb')].pivot(index=['arm','lo'],columns='cls',values=['eff','err','n']).round(3).to_string())
D=pd.read_csv('dca.csv'); H=R[(R.cls=='comb')&(R.E0==8.0)].set_index(['arm','lo']); O=[]
for r in D.itertuples():
    e,de=H.eff[(r.arm,r.lo)],H.err[(r.arm,r.lo)]; un=(r.under_flat+r.under_linear)/2; tot=r.capsule30+r.b12
    for nm,ef in (('acc only',1.),('with efficiency',e)):
        n=tot/ef-r.b12-un/ef; s=np.sqrt((r.e/ef)**2+(0 if ef==1 else (tot-un)/ef**2*de)**2+(.02*r.b12)**2+((r.under_linear-r.under_flat)/2)**2+(.03*tot)**2); O.append(dict(arm=r.arm,lo=r.lo,hi=r.hi,how=nm,eff=ef,net=n,e=s,g4=r.g4,e_g4=r.e_g4,ratio=n/r.g4,e_ratio=np.sqrt((s/r.g4)**2+(n/r.g4)**2*((r.e_g4/r.g4)**2+.06**2+.1**2))))
O=pd.DataFrame(O); O.to_csv('ratio_final.csv',index=False); print(O.round(3).to_string())
for h,g in O[O.lo<12].groupby('how'): 
    for a,k in g.groupby('arm'): print(h,a,'3-12 ms net %.2f+-%.2f'%(k.net.sum(),(k.e**2).sum()**.5),'G4 %.2f'%k.g4.sum(),'ratio %.2f+-%.2f'%(k.net.sum()/k.g4.sum(),np.hypot((k.e**2).sum()**.5/k.g4.sum(),k.net.sum()/k.g4.sum()*.13)))
