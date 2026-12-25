"""final.py -- data / simulation of late prompt second tracks with the full error budget -> final.csv, fig_second_tracks.png"""
import bench_ana as BA; from bench_ana import *; import pyarrow.dataset as ds
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FR=pd.read_csv(O+'sim_fraction.csv').query("count.str.startswith('FROZEN')",engine='python').set_index('arm'); BR=pd.read_csv(O+'bench_ratio.csv'); LF=pd.read_csv(O+'local_factor.csv')
# data: pairs/r2 (own arm fired, 25-76 ms, all |dt|); cosmics subtracted
DT={'A':(.354,.007,.017),'C':(.362,.008,.015)}; SYS=.02; PL=(1.03,.03); ED={'A':.012,'C':.017}; O_=[]
for a in 'AC':
    d,ds_,cos=DT[a]; D=d-cos; s,es=FR.frac[a],FR.err[a]; b=BR[(BR.arm==a)&(BR.ratio=='real/digi')].set_index('scale'); R,eR=b.value[1.0],b.err[1.0]; lf=LF[(LF.arm==a)&LF.probes.str.startswith('all')&LF['var'].isin(['tmin','tmax','g','cx','cy'])].factor; f,ef=lf.mean(),max(lf.max()-lf.min(),.02)/2+.01
    h=b.value.get(.5,np.nan); eh=b.err.get(.5,np.nan)
    B=dict(sim_stat=es/s,response=eR/R,data_stat=ds_/D,randoms=SYS/D,edges=ED[a],plastic_born=PL[1]/PL[0]); tot=np.sqrt(sum(v*v for v in B.values())); raw=D/s; main=raw/R; full=main/PL[0]; loc=full/f
    O_.append(dict(arm=a,data=D,sim=s,sim_err=es,response=R,response_err=eR,response_half_charge=h,response_half_err=eh,**{'rel_'+k:v for k,v in B.items()},ratio_no_response=raw,ratio_response=main,ratio=full,err=full*tot,sigma=(full-1)/(full*tot),local=f,local_err=ef,ratio_with_local=loc,err_with_local=loc*np.hypot(tot,ef/f)))
F=pd.DataFrame(O_).set_index('arm'); r=F.ratio; common=['randoms','plastic_born']; C2=np.array([[ (F.err[x]/r[x])**2 if x==y else sum(F['rel_'+k][x]*F['rel_'+k][y] for k in common) for y in 'AC'] for x in 'AC']); 
for nm,q in (('main',r),('with single-track term',F.ratio_with_local)):
    V=C2*np.outer(q,q); w=np.linalg.solve(V,np.ones(2)); w/=w.sum(); print(nm,'A and C together %.3f +- %.3f'%(w@q.values,(w@V@w)**.5),'C-A %.2f +- %.2f'%(q['C']-q['A'],(V[0,0]+V[1,1]-2*V[0,1])**.5))
print(F.T.round(3).to_string()); F.to_csv(O+'final.csv')
# figure: second tracks against separation, all |dt|, randoms from silent arms
rng=np.random.default_rng(1); H2=P+'/holistic/pairs/'; pr=pd.read_parquet(H2+'r2/own_pairs.parquet'); pr['arm']=pr.arm.astype(str); pr=pr[pr.ms.between(25,76)]; ON=pd.read_csv(H2+'r2/own_n.csv'); RT=pd.read_parquet(H2+'r2/rand_tracks.parquet'); RT['arm']=RT.arm.astype(str); RN={'A':.135,'C':.084}
E=np.array([0,12,24,40,60,80,100,120,150,180,220,260,320]); fig,ax=plt.subplots(1,3,figsize=(12.5,4.2),width_ratios=[1,1,.75]); tab=[]
for x,a in zip(ax,'AC'):
    N=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum(); g=pr[pr.arm==a].groupby('ev'); g=g.agg(n=('tb','size'),x1=('x_local','first'),x2=('x_local','last'),y1=('y_local','first'),y2=('y_local','last')); g=g[g.n==2]; sp=np.maximum(abs(g.x1-g.x2),abs(g.y1-g.y2)); h=np.histogram(sp,E)[0]
    r1=RT[RT.arm==a][['x_local','y_local']].to_numpy(); s1=pr[pr.arm==a][['x_local','y_local']].to_numpy(); n=200000; u,v=r1[rng.integers(len(r1),size=n)],s1[rng.integers(len(s1),size=n)]; hr=np.histogram(abs(u-v).max(1),E)[0]/n*RN[a]*1e3; k=1e5/N; W=np.diff(E)/20; y=(h*k-hr)*(F.data[a]/(DT[a][0])); ey=np.sqrt(h)*k
    f,sm,_,w=BA.simsep(a); den=None; m=np.histogram(sm,E,weights=w)[0]; m2=np.histogram(sm,E,weights=w**2)[0]; nrm=F.sim[a]*1e3/w.sum(); Q=pd.read_csv(O+'bench_eff.csv'); Q=Q[(Q.arm==a)&(Q.scale==1)]; q=(Q[Q.src=='real'].eff.values/Q[Q.src=='digi'].eff.values); q[0]=1; bc=np.digitize((E[1:]+E[:-1])/2,BA.B)-1; mm=m*nrm*q[bc]*F.response[a]/((m*nrm*q[bc]).sum()/(m*nrm).sum())*PL[0]; em=mm*np.sqrt(m2/np.maximum(m,1e-9)**2+F.rel_response[a]**2+PL[1]**2)
    c=(E[1:]+E[:-1])/2; x.stairs(mm/W,E,color='#2a6fb0',lw=1.6,label='$^{12}$B simulation × measured response'); x.fill_between(np.repeat(E,2)[1:-1],np.repeat((mm-em)/W,2),np.repeat((mm+em)/W,2),color='#2a6fb0',alpha=.2,lw=0); x.stairs(hr/W,E,color='0.6',lw=1,ls='--',label='random tracks (subtracted)'); x.errorbar(c,y/W,ey/W,fmt='o',ms=4,color='k',label='data, 25–76 ms'); x.set(xlabel='separation of the two tracks [mm]',ylabel='second tracks per $10^5$ tracked events, per 20 mm',title=f'Chamber {a}',ylim=(0,88 if a=='A' else 68),xlim=(0,320)); x.legend(frameon=False,fontsize=8.5)
    for i in range(len(c)): tab.append(dict(arm=a,lo=E[i],hi=E[i+1],data=y[i],data_err=ey[i],random=hr[i],expected=mm[i],expected_err=em[i]))
    chi=((y-mm)**2/(ey**2+em**2))[1:].sum(); print(a,'sum data %.0f expected %.0f'%(y.sum(),mm.sum()),'data/expected per bin',(y/np.maximum(mm,.1)).round(2),'+-',(np.hypot(ey/np.maximum(abs(y),.1),em/np.maximum(mm,.1))*y/np.maximum(mm,.1)).round(2))
pd.DataFrame(tab).to_csv(O+'separation.csv',index=False); x=ax[2]; x.axvline(1,color='0.6',lw=1)
for i,(l,c_,e_,col) in enumerate((('before (pairs r2,\nold response)',{'A':1.32,'C':1.62},{'A':.17,'C':.21},'0.6'),('now, main number',F.ratio,F.err,'k'),('now, with the\nsingle-track term',F.ratio_with_local,F.err_with_local,'#2a6fb0'))):
    for j,a in enumerate('AC'): x.errorbar(c_[a],-i-.22*j,xerr=e_[a],fmt='os'[j],color=col,ms=5,mfc=col if j==0 else 'w'); x.text(c_[a],-i-.22*j+.05,a,fontsize=8.5,color=col,ha='center',va='bottom')
x.set(yticks=[-.1,-1.1,-2.1],yticklabels=['before (pairs r2,\nold response)','now,\nmain number','now, with the\nsingle-track term'],xlabel='data / simulation',xlim=(.7,1.95),ylim=(-2.6,.4),title='All separations'); 
for x in ax: x.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(O+'fig_second_tracks.png',dpi=150)
