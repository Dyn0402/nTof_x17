"""dca.py -- item 2: distance of the early tracks from the capsule axis after removing 12B + cosmics (shape 35-74 ms, size from yield.csv fit), the flat part under the capsule from 40-90 mm, and Geant4. Plastic spectrum, liquid share. -> dca.csv, spec.csv, fig_origin.png, fig_plastic.png"""
from lib import *; import scint_cal as S, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
YL={'A':.81,'C':.67}; T=29.14; G=pd.read_parquet('cache/g4sel_moved.parquet'); GL=pd.read_parquet('cache/g4sel_lib.parquet'); B=np.r_[0:150:10.,150,200,300]; SL=[(3,5),(5,8),(8,12),(12,20)]
d=tracks(['run','arm','cls','ms','point_like','corner_fake','trig_this_arm','dca_source_mm','t_arr_ns','plastic_mv_this_arm','wall_mv_this_arm','pred_plastic','liq_A','liq_C','x_local','p0_y']); d=d[~d.point_like&~d.corner_fake&d.arm.isin(['A','C'])&b(d.trig_this_arm)&~((d.cls=='ded')&(d.ms<8))]
d['s']=np.where(d.t_arr_ns.abs()<120,1.,np.where(d.t_arr_ns.between(150,450),-.8,0.)); d=d[d.s!=0]; D=den(); F=pd.read_csv('ftree.csv')
# weight per track: s x (true own triggers per pulse / recorded own) / acc / 1
K=[]; E=np.r_[1.05,1.5,np.arange(2,30,1.),30,35,40,50,60,74]; i=np.digitize(d.ms,E)-1; d['w']=0.
for a in 'AC':
    for c in ('ded','par'):
        own=D[(D.arm==a)&(D.cls==c)].groupby('lo').own.sum().to_numpy(); f=F[(F.arm==a)&(F.cls==c)].sort_values('lo'); g=F[(F.arm==a)&F.lo.between(20,49)]; sc=(g.full*g.prot).sum()/(g.dream*g.prot).sum(); ft=np.where(f.lo>=12,f.dream*sc*7,f.full*7)*np.diff(E); mid=(E[1:]+E[:-1])/2; ac=np.mean([acc(E[:-1]+f_*np.diff(E),[a]*len(mid),[c]*len(mid)) for f_ in (.25,.75)],0); m=((d.arm==a)&(d.cls==c)).to_numpy(); n=D[(D.arm==a)&(D.cls==c)].drop_duplicates('key').protons.sum(); v=np.where(ac>.03,ft/own/ac,0.); d.loc[m,'w']=d.s[m]*v[i[m]]; K.append((a,c,n))
KP={(a,c):n for a,c,n in K}
def wt(q,a,lo):   # average of the classes by protons, or parasitic alone below 8 ms
    if lo<8: return q.w.to_numpy()
    t=KP[a,'ded']+KP[a,'par']; return q.w.to_numpy()*np.where(q.cls=='ded',KP[a,'ded']/t,KP[a,'par']/t)
eb=lambda lo,hi:np.exp(-lo/T)-np.exp(-hi/T); R=[]; H={}
for a in 'AC':
    q=d[d.arm==a]; L=q[q.ms>=35]; wl=wt(L,a,40); 
    for lo,hi in SL:
        z=q[(q.ms>=lo)&(q.ms<hi)]; wz=wt(z,a,lo); h=lambda x,w:(np.histogram(x,B,weights=w)[0],np.sqrt(np.histogram(x,B,weights=w*w)[0])); n,e=h(z.dca_source_mm,wz); l,el=h(L.dca_source_mm,wl); k=eb(lo,hi)/eb(35,74); y=n-k*l; ey=np.hypot(e,k*el); g=G[(G.a==a)&G.ms.between(lo,hi)]; gy,ge=np.histogram(g.dca,B,weights=g.w*YL[a])[0],np.sqrt(np.histogram(g.dca,B,weights=(g.w*YL[a])**2)[0])
        gl=GL[GL.a==a]; tail=np.histogram(gl.dca,B,weights=gl.w)[0]; al=gl.cap.astype(str).str.contains('wall'); tl=np.histogram(gl.dca[al],B,weights=gl.w[al])[0]; tl=tl/tl[:3].sum()
        # source shape from Geant4 (captures in the capsule wall) + linear background under it: fit 0-90 mm in two parts (0-30 sum, 30-90 bins)
        A=np.c_[tl[:9],np.ones(9),np.arange(9)*10.+5]; W=1/np.maximum(ey[:9],1e-9); x,*_=np.linalg.lstsq(A*W[:,None],y[:9]*W,rcond=None); cv=np.linalg.inv((A*W[:,None]).T@(A*W[:,None])); A2=A[:,:2]; x2,*_=np.linalg.lstsq(A2*W[:,None],y[:9]*W,rcond=None); A3=A[3:9,1:]; sb,*_=np.linalg.lstsq(A3*W[3:9,None],y[3:9]*W[3:9],rcond=None); under=(sb[0]+sb[1]*np.array([5,15,25])).sum(); flat=np.average(y[4:9],weights=W[4:9]**2)*3; raw=y[:3].sum(); er=np.hypot(ey[:3],0)@np.ones(3); er=np.sqrt((ey[:3]**2).sum()); g4c=gy[:3].sum(); eg=np.sqrt((ge[:3]**2).sum())
        R.append(dict(arm=a,lo=lo,hi=hi,capsule30=raw,e=er,b12=k*l[:3].sum(),under_flat=flat,under_linear=under,net=raw-flat,net_linear=raw-under,g4=g4c,e_g4=eg,ratio=(raw-flat)/g4c,ratio_linear=(raw-under)/g4c,e_ratio=np.hypot(eg/g4c,er/max(raw-flat,1e-9))*(raw-flat)/g4c,beyond60=y[6:].sum(),share_not_capsule=1-(raw-(flat+under)/2)*(1/(tl[:3].sum()/tl.sum()))/y.sum())); H[a,lo]=(y,ey,gy,ge,flat,under)
R=pd.DataFrame(R); R.to_csv('dca.csv',index=False); print(R.round(3).to_string())
fg,ax=plt.subplots(2,3,figsize=(12,6.6),sharex=True); c=(B[1:]+B[:-1])/2; wd=np.diff(B)/10
for r,a in enumerate('AC'):
    for j,(lo,hi) in enumerate(SL[:3]):
        y,ey,gy,ge,fl,un=H[a,lo]; x=ax[r,j]; x.errorbar(c,y/wd,ey/wd,fmt='o',ms=3,color='k',lw=.8,label='data after removal of $^{12}$B'); x.stairs(gy/wd,B,color='#c0392b',label='Geant4 captures'); x.axhline(fl/3,ls='--',lw=1,color='#8c6bb1',label='level at 40-90 mm'); x.set(xlim=(0,300),title=f'{a}, {lo}-{hi} ms'); x.grid(alpha=.25)
ax[0,0].legend(frameon=False,fontsize=8); [x.set_xlabel('distance from the capsule axis [mm]') for x in ax[1]]; [x.set_ylabel('tracks per pulse and 10 mm') for x in ax[:,0]]; fg.tight_layout(); fg.savefig('fig_origin.png',dpi=150)
# plastic energy
d=d[(d.dca_source_mm<30)|(d.dca_source_mm>60)]; p=d.pred_plastic.map({'L':1,'R':2}); En=np.full(len(d),np.nan)
for a in 'AC':
    for k in (1,2): m=((d.arm==a)&(p==k)).to_numpy(); En[m]=S.plastic_MeV(d.plastic_mv_this_arm[m],f'{a}{k}')[0]
d['En']=En; print('late median MeV per predicted bar',{(a,k):round(d.En[(d.arm==a)&(p==k)&(d.ms>35)&(d.dca_source_mm<30)].median(),2) for a in 'AC' for k in (1,2)})
eE=np.array([3.4,4.0,4.6,5.2,5.8,6.4,7.0,7.7,8.5,10,14]); fg,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=True); O=[]
for r,a in enumerate('AC'):
    for cn,cm in (('capsule',d.dca_source_mm<30),('far',d.dca_source_mm>60)):
        L=d[(d.arm==a)&cm&(d.ms>=35)]; hl=np.histogram(L.En,eE,weights=wt(L,a,40))[0]; el=np.histogram(L.En,eE,weights=wt(L,a,40)**2)[0]
        for lo,hi in SL:
            z=d[(d.arm==a)&cm&(d.ms>=lo)&(d.ms<hi)]; w=wt(z,a,lo); k=eb(lo,hi)/eb(35,74); y=np.histogram(z.En,eE,weights=w)[0]-k*hl; e=np.sqrt(np.histogram(z.En,eE,weights=w*w)[0]+k*k*el); g=GL[(GL.a==a)&((GL.dca<30) if cn=='capsule' else (GL.dca>60))]; gh=np.histogram(g.P,eE,weights=g.w)[0]; ge=np.sqrt(np.histogram(g.P,eE,weights=g.w**2)[0]); t=y.sum(); mean=(y*(eE[1:]+eE[:-1])/2).sum()/t
            lq=b(z['liq_'+a]); lL=b(L['liq_'+a]); wl=wt(L,a,40); fl=(w[lq].sum()-k*wl[lL].sum())/(w.sum()-k*wl.sum()); efl=np.sqrt((w[lq]**2).sum()+(k**2*wl[lL]**2).sum())/abs(w.sum()-k*wl.sum())
            O.append(dict(arm=a,c=cn,lo=lo,hi=hi,sum=t,above7p7=y[7:].sum()/t,e_above=np.sqrt((e[7:]**2).sum())/t,mean=mean,e_mean=np.sqrt(((e*((eE[1:]+eE[:-1])/2-mean))**2).sum())/t,liq_share=fl,e_liq=efl,liq_late=wl[lL].sum()/wl.sum(),**{f'f{x:.1f}':v for x,v in zip(eE,(y/t).round(3))},g4_above=gh[7:].sum()/gh.sum(),g4_mean=(gh*(eE[1:]+eE[:-1])/2).sum()/gh.sum(),g4_n=len(g)))
            if (lo==5 or lo==8): ax[r].errorbar((eE[1:]+eE[:-1])/2+(.05 if lo==8 else 0),y/t/np.diff(eE),e/t/np.diff(eE),fmt=('o' if lo==5 else 's'),ms=4,mfc=None if cn=='capsule' else 'none',color='k' if cn=='capsule' else '#8c6bb1',lw=.8,label=f'{cn}, {lo}-{hi} ms')
        if cn=='capsule': ax[r].stairs(gh/gh.sum()/np.diff(eE),eE,color='#c0392b',label='Geant4 captures, capsule tracks')
    ax[r].set(xlabel='energy in the plastic [MeV]',title=f'chamber {a}',ylim=(-.05,1.)); ax[r].grid(alpha=.25)
ax[0].legend(frameon=False,fontsize=8); ax[0].set_ylabel('share of tracks per MeV'); fg.tight_layout(); fg.savefig('fig_plastic.png',dpi=150); O=pd.DataFrame(O); O.to_csv('spec.csv',index=False); print(O.round(3).to_string())
