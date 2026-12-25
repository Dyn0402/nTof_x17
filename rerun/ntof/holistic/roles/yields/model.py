"""model.py -- time spectrum of the emulated triggers, production, 1-79 ms: absolute prediction (no fit) and free fit, per arm; dedicated/parasitic ratio; residuals against neutron energy -> fig_time_spectrum.png, fig_linearity.png, model_fit.csv"""
from tau import *; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy.optimize import nnls
b=np.r_[np.arange(1,12,.5),np.arange(12,25,1),np.arange(25,79,3)]; m=np.sqrt(b[1:]*b[:-1]); w=np.diff(b); COS=23.46
def comps(d): return np.stack([shape(b,.5),shape(b/(1+d),0.),np.exp(-b[:-1]/29.14)-np.exp(-b[1:]/29.14)],1)
def fit(y,e,cos,ds=np.arange(0,.41,.02),lo=1.,sy=.015):
    k=b[:-1]>=lo-1e-9; E=np.sqrt(e**2+(sy*y)**2); best=None; c=[]
    for d in ds:
        A=comps(d); n=A.sum(0); x,r=nnls((A/n)[k]/E[k][:,None],(y-cos)[k]/E[k]); c.append(r**2)
        if best is None or r**2<best[0]: best=(r**2,d,x,A/n)
    c=np.array(c); ok=np.array(ds)[c<c.min()*(1+1/(k.sum()-4))+0]; return best,(ok.min(),ok.max()),k.sum()-4,c
if __name__=='__main__':
    rows=[]; F={}
    sel=[('all',lambda T:np.ones(len(T),bool),1.,None)]+[(ARM[a],lambda T,a=a:T.arm==a,.25,None) for a in range(4)]+[('dedicated',lambda T:np.ones(len(T),bool),1.,lambda B:B.q>.86),('parasitic',lambda T:np.ones(len(T),bool),1.,lambda B:B.q<=.86)]
    for n,s,ca,bk in sel:
        y,e,Q,nb=hist(s,None,b,bk); y,e=y/Q,e/Q; cos=COS*ca*w*1e-3*nb/Q
        B_,rg,nd,c=fit(y,e,cos); x=B_[2]; F[n]=(y,e,cos,B_,Q,nb); A=(B_[3])/np.sqrt(e**2+(.015*y)**2)[:,None]; cv=np.sqrt(np.diag(np.linalg.pinv(A.T@A)))
        rows.append(dict(sample=n,Q=Q,thin=x[0],e_thin=cv[0],flux_shape=x[1],e_flux=cv[1],d=B_[1],d_lo=rg[0],d_hi=rg[1],b12=x[2],e_b12=cv[2],chi2=B_[0],ndf=nd))
    R=pd.DataFrame(rows); R.to_csv(D+'model_fit.csv',index=False); print(R.round(2).to_string())
    y,e,cos,B_,Q,nb=F['all']; A,x=B_[3],B_[2]; mu=A@x+cos; print('residual data/fit-1 [%] against E_n [meV]'); 
    for i in range(len(m)): print(f'{m[i]:5.1f} ms {1e3*E_of_t(m[i]):8.2f} meV {100*(y[i]/mu[i]-1):6.2f} +- {100*e[i]/mu[i]:.2f}',end=' | ' if i%3<2 else '\n')
    G=pd.read_csv(D+'absg4.csv'); G=G[G.edge_scale==1].set_index('src'); PB=G.loc['12B CFRP (measured pose)','total']; PA=G.loc['captures capsule Al','total']; PE=G.loc['captures elsewhere in the model','total']
    S0=shape(b,.5); S0=S0/S0.sum(); eb=np.exp(-b[:-1]/29.14)-np.exp(-b[1:]/29.14); p12=PB*eb; pal=(PA+PE)*S0; pred=p12+pal+cos; lo_=.65*p12+.9*pal+cos; hi_=1.35*p12+1.1*pal+cos; print('data/prediction per bin',(y/pred).round(2)); 
    plt.rcParams.update({'font.size':10.5,'axes.linewidth':.7}); fg,(ax,a2)=plt.subplots(2,1,figsize=(8,7),sharex=True,gridspec_kw=dict(height_ratios=[3,1.1],hspace=.06))
    ax.fill_between(m,lo_/w,hi_/w,color='#9ecae1',alpha=.6,lw=0,label='absolute prediction: capsule and chamber captures,\n$^{12}$B (±35 %), cosmics (no free parameter)'); ax.plot(m,mu/w,color='#c0392b',lw=1.3,label='fit: sum'); eb1=np.exp(-b[:-1]/29.14)-np.exp(-b[1:]/29.14)
    ax.plot(m,x[2]*A[:,2]/w,'--',color='#2c7fb8',lw=1,label=f'fit: $^{{12}}$B, {x[2]:.0f} per pulse'); ax.plot(m,x[0]*A[:,0]/w,':',color='#31a354',lw=1.4,label=f'fit: captures with a 1/v cross section, {x[0]:.0f}'); ax.plot(m,x[1]*A[:,1]/w,'-.',color='#e6842a',lw=1.1,label=f'fit: shape of the neutron flux, {x[1]:.0f}'); ax.plot(m,cos/w,color='grey',lw=.8,label='cosmics (beam off, fixed)')
    ax.errorbar(m,y/w,e/w,fmt='o',ms=2.8,color='k',lw=.7,label='data (full pulse trees, no dead time)',zorder=5); ax.set(xscale='log',yscale='log',ylabel='triggers per ms and 7×10$^{12}$ protons',ylim=(.012,70),xlim=(.95,90)); ax.legend(frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(0,.05)); ax.grid(alpha=.2)
    a2.errorbar(m,y/mu,e/mu,fmt='o',ms=2.5,color='#c0392b',lw=.7,label='data / fit'); a2.plot(m,y/pred,'-',color='#2c7fb8',lw=1.2,label='data / absolute prediction (central)'); a2.axhline(1,color='grey',lw=.6); a2.set(xlabel='time since the γ-flash [ms]',ylabel='ratio',yscale='log',ylim=(.8,20)); a2.set_yticks([1,2,5,10]); a2.set_yticklabels([1,2,5,10]); a2.legend(frameon=False,fontsize=8.5); a2.set_xticks([1,2,5,10,20,50]); a2.set_xticklabels([1,2,5,10,20,50]); a2.grid(alpha=.2)
    fg.savefig(D+'fig_time_spectrum.png',dpi=150,bbox_inches='tight')
    yd,ed,cd=F['dedicated'][:3]; yp,ep,cp=F['parasitic'][:3]; r=(yd-cd)/(yp-cp); er=r*np.hypot(ed/(yd-cd),ep/(yp-cp)); fg,ax=plt.subplots(figsize=(7.2,4.4)); ax.errorbar(m,r,er,fmt='o',ms=3,color='#c0392b',lw=.8); ax.axhline(1,color='grey',lw=.7); ax.set(xscale='log',xlabel='time since the γ-flash [ms]',ylabel='dedicated / parasitic, triggers per proton',ylim=(.85,1.25)); ax.set_xticks([1,2,5,10,20,50]); ax.set_xticklabels([1,2,5,10,20,50]); ax.grid(alpha=.2); fg.savefig(D+'fig_linearity.png',dpi=150,bbox_inches='tight'); print('ded/par',np.c_[m,r,er].round(3).tolist()); print('mean ded/par 4-12',[(yd-cd)[(b[:-1]>=l)&(b[1:]<=h)].sum()/(yp-cp)[(b[:-1]>=l)&(b[1:]<=h)].sum() for l,h in((1,2),(2,4),(4,8),(8,12),(12,25),(25,79))])
