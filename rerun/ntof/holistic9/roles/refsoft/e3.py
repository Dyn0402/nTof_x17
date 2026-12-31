import numpy as np
o=np.load('../../holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; print(L); ix=[L.index(k) for k in('W0.5-0.8','W0.8-1.2','W1.2-2','P1-1.75','P1.75-2.5','P2.5-3','P3-5','P5-7')]; N=[L[i] for i in ix]; rng=np.random.default_rng(2); T=20000
# log slope of the band contents with energy scale: from e1/e2 spectra of G4 all classes: d ln N / d ln E
D={p:o['d_'+p][:,ix].sum(0) for p in('none','B4C','3He')}; 
G={p:o['g_'+p][:,:,ix].sum(1) for p in D}; E={p:o['g_'+('E_3He' if p=='3He' else 'E_none')][:,:,ix].sum(1) for p in D}; GV={p:np.sqrt((o['gv_'+p]+o['gv_'+('E_3He' if p=='3He' else 'E_none')])[:,:,ix].sum((0,1))) for p in D}
aL=dict(none=(.92,.15),B4C=(.75,.2),**{'3He':(.64,.09)})
# scale slope per band, data shape: contents change with scale s: numerically from a local power/exponential between band edges
ed={'W0.5-0.8':(.5,.8),'W0.8-1.2':(.8,1.2),'W1.2-2':(1.2,2),'P1-1.75':(1,1.75),'P1.75-2.5':(1.75,2.5),'P2.5-3':(2.5,3),'P3-5':(3,5),'P5-7':(5,7)}
def slopes(d):
    out=[]; dens=np.array([d[i]/(ed[n][1]-ed[n][0]) for i,n in enumerate(N)]); mid=np.array([np.mean(ed[n]) for n in N]); 
    for i,n in enumerate(N):
        g=[j for j in range(len(N)) if N[j][0]==n[0]]; a,b=ed[n]; f=lambda e:np.exp(np.interp(e,mid[g],np.log(dens[g]))) 
        out.append((a*f(a)-b*f(b))/d[i])
    return np.array(out)
R={}
corr=dict(fl=rng.normal(.96,.02,T),oth=np.exp(rng.normal(0,.25,T)),ei=rng.normal(1,.15,T),eff=rng.normal(1,.15,T),wall=rng.normal(0,.03,T),plas=rng.normal(0,.025,T),hyd=rng.normal(1.,.08,T))
for p in D:
    sl=slopes(D[p]); per=rng.normal(0,.02,(T,)); wp=rng.normal(0,.04 if p!='3He' else .03,T); M=np.zeros((T,len(ix)))
    al=rng.normal(*aL[p],T).clip(0); al=al/1.
    for i in range(len(ix)):
        s=(corr['wall']+wp) if N[i][0]=='W' else (corr['plas']+per); d=D[p][i]*(1+sl[i]*s)
        g=G[p][:,i]; e=E[p][:,i]; oth=g[2:].sum(); eo=e[2:].sum(); M[:,i]=d-corr['fl']*(corr['hyd']*(g[0]+e[0])+al*corr['eff']*(g[1]+corr['ei']*e[1])+corr['oth']*(oth+corr['ei']*eo))+rng.normal(0,GV[p][i],T)
    R[p]=M; h=M[:,6]+M[:,7]; c0=D[p][6]+D[p][7]; print(p,'hard data %.0f missing %.0f +- %.0f = %.0f +- %.0f %%'%(c0,np.median(h),h.std(),100*np.median(h/(c0*(1+0))),100*(h/c0).std())); print('   band missing',dict(zip(N,[f'{np.median(M[:,i]):.0f}+-{M[:,i].std():.0f}' for i in range(len(ix))])))
    r=M[:,7]/M[:,6]; w=M[:,0]/h; b=M[:,5]/h; print('   5-7/3-5 %.2f +- %.2f ; W.5-.8/hard %.2f +- %.2f ; 2.5-3/hard %.2f +- %.2f ; 1-1.75/hard %.2f +- %.2f'%(np.median(r),np.std(r),np.median(w),(np.percentile(w,84)-np.percentile(w,16))/2,np.median(b),b.std(),np.median(M[:,3]/h),(M[:,3]/h).std()),'slopes',sl.round(1))
for a,b in(('none','3He'),('B4C','3He'),('none','B4C')):
    f=lambda p,i,j:R[p][:,i]/(R[p][:,j])
    q=(R[a][:,7]/R[a][:,6])/(R[b][:,7]/R[b][:,6]); w=(R[a][:,0]/(R[a][:,6]+R[a][:,7]))/(R[b][:,0]/(R[b][:,6]+R[b][:,7])); print(a,'/',b,'double ratio 5-7/3-5: %.2f +- %.2f ; walls per hard %.2f +- %.2f'%(np.median(q),(np.percentile(q,84)-np.percentile(q,16))/2,np.median(w),(np.percentile(w,84)-np.percentile(w,16))/2))
