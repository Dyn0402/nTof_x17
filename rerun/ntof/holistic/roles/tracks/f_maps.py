import numpy as np,matplotlib.pyplot as plt
M=np.load('cache/t2_maps.npz')
for w in ('late','mid'):
    f,ax=plt.subplots(4,6,figsize=(18,12))
    for i,a in enumerate('ABCD'):
        n=M[f'{a}_{w}_n'].astype(float)
        for j,(q,t) in enumerate((('n','tracks / 5 mm cell'),('q_total','median charge [ADC]'),('chi2','median chi2/dof x'),('chi2y','median chi2/dof y'),('u90','median x_q_u90 [ns]'),('dca','median miss distance [mm]'))):
            z=n if q=='n' else np.where(n>=20,M[f'{a}_{w}_{q}'],np.nan); lo,hi=np.nanpercentile(z,[2,98])
            h=ax[i,j].imshow(z.T,origin='lower',extent=(-200,200,-200,200),vmin=lo,vmax=hi,cmap='viridis'); f.colorbar(h,ax=ax[i,j],shrink=.8); ax[i,j].set_title(f'{a}: {t}',fontsize=8); ax[i,j].tick_params(labelsize=7)
    for x in ax[-1]: x.set_xlabel('x_local [mm]',fontsize=8)
    for x in ax[:,0]: x.set_ylabel('y_local [mm]',fontsize=8)
    f.tight_layout(); f.savefig(f'fig_maps_{w}.png',dpi=75); plt.close(f)
