"""map2.py -- 25 mm maps of T (mean of the X and Y view fits, corr(X,Y)>0.5, both views unsaturated) for A, C, D; split halves of the events; saves map2.npz and figure maps.png"""
from fl import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=np.arange(-200,201,25.); C=(F[1:]+F[:-1])/2; rng=np.random.default_rng(4); out={}
def ev(arm,cmin=.5):
    z=np.load(H/f'cos_{arm}.npz'); X,Y=z['x_S'].astype(float),z['y_S'].astype(float)
    n=lambda S:(S-S.mean(1,keepdims=True))/np.maximum(S.std(1,keepdims=True),1e-9)
    k=(z['x_sat']==0)&(z['y_sat']==0)&(z['x_nsig']>=4)&(z['y_nsig']>=4)&((n(X)*n(Y)).mean(1)>cmin)
    d=dict(X=X[k]/X[k].max(1,keepdims=True),Y=Y[k]/Y[k].max(1,keepdims=True),u=199.29-z['x_cen'][k],v=z['y_cen'][k]-199.29)
    for a in ('run','tm','v_fit','eid','sub','x_tan_pass','y_tan_pass','x_q','y_q','x_smax','y_smax','x_nsig','y_nsig'): d[a]=z[a][k]
    return d
m=lambda S:np.median(S,0)
def main():
    for arm in 'ACD':
        G=fitter(arm); d=ev(arm); vr=d['v_fit']/d['v_fit'].mean(); i,j=np.digitize(d['v'],F)-1,np.digitize(d['u'],F)-1; h=rng.random(len(i))<.5
        M={k:np.full((16,16),np.nan) for k in ('T','Tx','Ty','Th0','Th1','n','t0','vr','hwx')}
        for a in range(16):
            for b in range(16):
                k=(i==a)&(j==b); n=k.sum(); M['n'][a,b]=n
                if n<30: continue
                f=G.fit(m(d['X'][k])); g=G.fit(m(d['Y'][k])); s=vr[k].mean(); M['vr'][a,b]=s
                M['Tx'][a,b],M['Ty'][a,b]=f[1]*s,g[1]*s; M['T'][a,b]=(f[1]+g[1])/2*s; M['t0'][a,b]=(f[0]+g[0])/2; M['hwx'][a,b]=hw(m(d['X'][k]))[1]*s
                if n>=60:
                    for q,l in ((h,'Th0'),(~h,'Th1')): M[l][a,b]=np.mean([G.fit(m(d[p][k&q]))[1] for p in 'XY'])*s
        out.update({f'{arm}_{k}':v for k,v in M.items()}); T=M['T']
        bad=(abs(M['Tx']-M['Ty'])>120)|(T<450)|(T>1450); T[bad]=np.nan
        s=np.isfinite(M['Th0']+M['Th1'])&np.isfinite(T); print(arm,len(i),'cells',np.isfinite(T).sum(),'mean',np.nanmean(T).round(0),'rms',np.nanstd(T).round(0),'min/max',np.nanmin(T).round(0),np.nanmax(T).round(0),'rms/mean',(np.nanstd(T)/np.nanmean(T)).round(3),
          'half-half corr',np.corrcoef(M['Th0'][s],M['Th1'][s])[0,1].round(3),'half diff/2 rms',(np.std((M['Th0']-M['Th1'])[s])/2).round(1),'X-Y rms',np.nanstd((M['Tx']-M['Ty'])[s]).round(1),'X/Y corr',np.corrcoef(M['Tx'][s],M['Ty'][s])[0,1].round(3))
    np.savez(H/'map2.npz',C=C,**out)
    fig,ax=plt.subplots(1,3,figsize=(15,4.6))
    for x,arm in zip(ax,'ACD'):
        T=out[f'{arm}_T']; q=x.pcolormesh(F,F,T/np.nanmedian(T),vmin=.8,vmax=1.25,cmap='viridis'); x.set_title(f'chamber {arm}: T / median ({np.nanmedian(T):.0f} ns)'); x.set_xlabel('x local (mm)'); x.set_ylabel('y local (mm)'); x.set_aspect('equal'); fig.colorbar(q,ax=x)
    fig.tight_layout(); fig.savefig(H/'maps.png',dpi=75)
if __name__=='__main__': main()
