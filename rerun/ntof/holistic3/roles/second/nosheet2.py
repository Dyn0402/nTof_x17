"""nosheet2.py -- as nosheet.py, but the trigger smearing is repeated with 10 seeds and averaged (seed scatter reported). Main estimate 'direct': pairs of the new runs alone. Check 'paired': old expectation (with the large old sample) x new/old. -> nosheet_final.csv, fig_nosheet.png"""
from lib2 import *; import glob; sys_=__import__('sys'); sys_.path.insert(0,W2+'holistic2/geant'); import truth2 as T2; from concurrent.futures import ProcessPoolExecutor
SQ=np.array([0,12,24,40,60,80,120,180,1e4]); R=pd.read_csv(S+'ratio_base.csv').set_index(['arm','half']); P=pd.read_parquet(S+'sim_pairs.parquet'); TN=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); w='w_10.9_7'; OLD=pd.read_csv('ratio.csv'); OLD=OLD[OLD.half=='all'].set_index(['build','arm']); NS=10; NB=997
EFF={}; FN={}
for a in 'AC':
    t=TN[TN.arm==G4[a]]; m=t.kind=='pair'; h0=np.histogram(t.s[m],SQ,weights=t[w][m])[0]/t[w].sum()*1e5; q=P[(P.arm==a)&(P.kind=='pair')]; EFF[a]=np.histogram(q.s,SQ,weights=q.w)[0]/h0
    FN[a]=dict(near=1e5*t[w][t.kind=='near'].sum()/t[w].sum(),xray=1e5*t[w][t.xr].sum()/t[w].sum())
def job(x):      # sums per (seed, arm, bin of events): n, folded pairs, near, xray, pairs>24, tracked per class
    t,i=x; O=np.zeros((NS,2,NB,5))
    for s in range(NS):
        _,_,e=T2.one((i+1000*s,S+f'wr/{t}_{i}_arms.parquet'))
        for k,a in enumerate('AC'):
            u=e[e.arm==G4[a]]; g=(u.event%NB).to_numpy(); pr=(u.kind=='pair').to_numpy(); f=np.where(pr,EFF[a][np.clip(np.digitize(u.s.fillna(0),SQ)-1,0,7)],0)
            for c,v in enumerate((np.ones(len(u)),f,(u.kind=='near').to_numpy()*1.,u.xr.to_numpy()*1.,(pr&(u.s>24)).to_numpy()*1.)): O[s,k,:,c]=np.bincount(g,v,NB)
    return O
if __name__=='__main__':
    TG=('w09','n09','p12','n12'); 
    with ProcessPoolExecutor(2) as X: L=list(X.map(job,[(t,i) for t in TG for i in range(13)]))
    Z={t:np.concatenate(L[13*j:13*j+13],2) for j,t in enumerate(TG)}   # seed, arm, bin, col
    rng=np.random.default_rng(8); W=rng.poisson(1,(1000,13*NB)).astype(float); W[0]=1; F=[]
    def b(t,k):
        m=np.einsum('ab,sbc->asc',W,Z[t][:,k]); r=1e5*m[...,1:]/m[...,:1]; return r.mean(1),r[0].std(0,ddof=1),m[...,0].mean(1)/6.5e6
    for old,new,nm in (('w09','n09','drawn: 0.6 Al + 0.9 fibre, 23.0 mm'),('p12','n12','published: 0.5 Al + 1.2 fibre, 25.0 mm')):
        Y=[];Yp=[]
        for k,a in enumerate('AC'):
            (x,sx,tx),(y,sy,ty)=b(old,k),b(new,k); r=R.loc[(a,'all')]; o=OLD.loc[(old,a)]; xr0=r.expected-r['pair']-r.rest; base=np.sqrt(max(r.exp_err**2-3.55**2 if a=='A' else r.exp_err**2-3.85**2,0))
            rest=r.rest*y[0,1]/FN[a]['near']; xr=xr0*y[0,2]/x[0,2]; m=y[0,0]+rest+xr+o['false']; ey=y[1:,0].std(); em=np.sqrt((base*m/r.expected)**2+ey**2+o.false_err**2); q=o.data/m; er=q*np.hypot(o.data_err/o.data,em/m); Y.append((q,er))
            rt=y/x; mp=o.pairs*rt[0,0]+o['rest']*rt[0,1]+xr+o['false']; epm=np.sqrt((base*mp/r.expected)**2+(o.pairs*rt[1:,0].std())**2+(o.pairs_err)**2+o.false_err**2); qp=o.data/mp; Yp.append((qp,qp*np.hypot(o.data_err/o.data,epm/mp)))
            F.append(dict(build=new,name=nm,arm=a,data=o.data,data_err=o.data_err,with_sheet=o.ratio,with_err=o.err,expected=m,exp_err=em,ratio=q,err=er,excess=o.data-m,excess_err=np.hypot(o.data_err,em),paired=qp,paired_err=Yp[-1][1],pairs=y[0,0],pairs_err=ey,seed_scatter=sy[0],pairs_change=rt[0,0],pairs_change_err=rt[1:,0].std(),true24=y[0,3],true24_err=y[1:,3].std(),trig_change=(ty/tx)[0],trig_change_err=(ty/tx)[1:].std(),tracked_per_decay=ty[0]))
        def cb(Y): v=[1/e**2 for _,e in Y]; return sum(q*z for (q,_),z in zip(Y,v))/sum(v),np.hypot(sum(v)**-.5,.05)
        A_,B_=cb(Y),cb(Yp); F.append(dict(build=new,name=nm,arm='both',with_sheet=OLD.ratio[old,'both'],with_err=OLD.err[old,'both'],ratio=A_[0],err=A_[1],paired=B_[0],paired_err=B_[1]))
    o=pd.DataFrame(F); o.to_csv('nosheet_final.csv',index=False); print(o.drop(columns='name').round(3).T.to_string())
    q=o[o.pairs_change.notna()]; v=1/q.pairs_change_err**2; print('mean change of pairs per trigger %.3f +- %.3f  chi2 %.1f / 3'%((q.pairs_change*v).sum()/v.sum(),v.sum()**-.5,(((q.pairs_change-(q.pairs_change*v).sum()/v.sum())**2)*v).sum()))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); f,ax=plt.subplots(figsize=(6.9,4.4)); lab=[];p=0
    for bl,ti in (('n09','drawn, 23 mm'),('n12','published, 25 mm')):
        for a in ('A','C','both'):
            z=o[(o.build==bl)&(o.arm==a)].iloc[0]; ax.errorbar(p-.1,z.with_sheet,z.with_err,fmt='s',color='#a0a0a0',capsize=2,label='with the rear sheet (wrong for July)' if p==0 else None); ax.errorbar(p+.1,z.ratio,z.err,fmt='o',color='#2a6fbb',capsize=2,label='without the sheet' if p==0 else None); lab.append(a if a=='both' else f'chamber {a}'); p+=1
        ax.text(p-2,1.57,ti,ha='center'); p+=.5
    ax.axhline(1,color='#999',ls=':'); ax.set_xticks([0,1,2,3.5,4.5,5.5],lab,fontsize=9.5); ax.set(ylim=(.8,1.62),ylabel='second tracks, data / simulation'); ax.legend(frameon=False,loc='lower left',fontsize=9); f.tight_layout(); f.savefig('fig_nosheet.png',dpi=150)
