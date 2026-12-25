import numpy as np,pandas as pd,simlib,matplotlib.pyplot as plt,warnings; warnings.filterwarnings('ignore')
c=['tag','ev','ms','x_q_sum','y_q_sum','chi2dof_x','chi2dof_y','q_total','x_q_u90','y_q_u90','x_n_strips','lnxy','tanx','tany','x_local','y_local','dca_source_mm']
q=np.array([500,800,1200,1800,2700,4000,7000,14000]); m=np.sqrt(q[1:]*q[:-1]); f,ax=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for j,a in enumerate('AC'):
    have=pd.read_parquet(f'cache/trk_{a}.parquet').columns; cc=[z for z in c if z in have]
    d0=pd.read_parquet(f'cache/trk_{a}.parquet',columns=cc,filters=[('gated','==',True),('cosmic','==',False),('ms','>=',12),('run','>=',84)]); d=d0[d0.ms>=26]; s=simlib.b12(a)
    for i,p in enumerate('xy'):
        for z,n,col in ((d,'data','k'),(s,'digitised 12B','C1')):
            g=z.groupby(pd.cut(z[p+'_q_sum'],q))['chi2dof_'+p]; Q=g.quantile([.16,.5,.84]).unstack(); N=g.size(); b=ax[i,j]; 
            if n=='data': b.fill_between(m,Q[.16],Q[.84],color='.85'); b.errorbar(m,Q[.5],1.25*(Q[.84]-Q[.16])/2/np.sqrt(N),fmt='ko',label='data median (band 16-84 %)')
            else: b.errorbar(m,Q[.5],1.25*(Q[.84]-Q[.16])/2/np.sqrt(N),fmt='-',color=col,label=n)
            print(a,p,n,Q[.5].round(2).tolist())
        b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(500,14000); b.set_ylim(.4,500); b.set_title(f'chamber {a}, {p} view'); b.set_ylabel(r'$\chi^2$ per degree of freedom'); b.set_xlabel('charge of the view [ADC]')
    ax[0,0].legend(fontsize=8)
    # non-pointing cut
    fa=pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','s','yy']); d=d.merge(fa,on=['tag','ev'])
    for p in 'xy':
        lq=np.log(d[p+'_q_sum'].clip(100)); t=np.log(d['chi2dof_'+p]); g=t.groupby(lq.round(1)).median(); d['r'+p]=t-np.interp(lq,g.index.values,g.values)
    near=d.s.abs()<40; far=d.s.abs()>60; 
    for cut in (.5,.7,1.,1.5,2.):
        k=(d.rx<cut)&(d.ry<cut); print(a,'cut excess ln chi2 <',cut,'near kept %.4f far kept %.4f far share %.4f -> %.4f'%(k[near].mean(),k[far].mean(),far.mean(),far[k].mean()))
    # captures: 12-16 ms pointing against the capture library
    try:
        S=simlib.cap(a); e=d0[(d0.ms<16)].merge(fa,on=['tag','ev']); e=e[e.s.abs()<40]; from scipy.stats import ks_2samp
        print(a,'12-16 ms n',len(e),'cap n',len(S),{z:(round(ks_2samp(e[z],S[z]).statistic,3),round(float(e[z].median()),2),round(float(S[z].median()),2)) for z in ('q_total','x_n_strips','chi2dof_x','chi2dof_y','x_q_u90','y_q_u90') if z in S})
    except Exception as x: print('cap',repr(x)[:200])
f.tight_layout(); f.savefig('fig_chi2_charge.png',dpi=110)
