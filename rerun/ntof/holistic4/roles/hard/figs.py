"""figs.py -- fig_time.png (hard counts per beam neutron), fig_topology.png (coincidence shares against time) + missing.csv"""
from lib import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95]); c=(T[1:]*T[:-1])**.5; En=5.2276e-3*(19.45/T)**2; phi=np.array([ana.npulse(En[i+1],En[i]) for i in range(len(T)-1)])/1e5
bb=['A1','A2','B2']; ii=[BARS.index(b) for b in bb]; H={}; rows=[]; NM=dict(none='no target',B4C='B₄C',**{'3He':'³He capsule'})
def mc(s):
    b=bars(loadmc(s)); k=np.isin(b[:,4],ii)&(b[:,0]>3)&(b[:,0]<7); return np.histogram(b[k,1],T,weights=b[k,2])[0],np.histogram(b[k,1],T,weights=b[k,2]**2*4)[0]
fg,ax=plt.subplots(1,3,figsize=(10.5,3.7))
for a,p in zip(ax,NM):
    d,v=cube(p,T,[3,7],bars_=bb); d=d.sum((0,2)); v=v.sum((0,2)); g,vg=mc(p); e,ve=mc('E_3He' if p=='3He' else 'E_none'); m=g+e; s=np.sqrt(vg+ve)
    a.fill_between(T,np.r_[(m-s)/phi,((m-s)/phi)[-1]],np.r_[(m+s)/phi,((m+s)/phi)[-1]],step='post',color='#2a78d6',alpha=.25,lw=0); a.stairs(m/phi,T,color='#2a78d6',label='Geant4 (with beam edge)'); a.stairs(g/phi,T,color='#2a78d6',ls=':',label='Geant4 without beam edge'); a.errorbar(c,d/phi,np.hypot(np.sqrt(v),.05*d)/phi,fmt='o',ms=4,color='k',label='data, 5 % scale error'); a.errorbar(c,(d-m)/phi,np.sqrt(v+s**2+(.05*d)**2)/phi,fmt='s',ms=4,mfc='w',color='#d1495b',label='data − Geant4')
    a.set(title=NM[p],xlabel='time since the flash [ms]',xscale='log',ylim=(-3.5 if p=='3He' else -1,None)); a.set_xticks([1,2,5,10,20]); a.set_xticklabels([1,2,5,10,20]); a.minorticks_off(); a.axhline(0,color='.7',lw=.7)
    for i in range(len(c)): rows.append(dict(per=p,t0=T[i],t1=T[i+1],beam_n=phi[i]*1e5,data=d[i],e_data=np.hypot(v[i]**.5,.05*d[i]),g4=g[i],edge=e[i],e_g4=s[i],missing=d[i]-m[i],ratio=d[i]/m[i],e_ratio=d[i]/m[i]*np.hypot(s[i]/m[i],.05)))
ax[0].set_ylabel('pulses of 3–7 MeV in A1, A2, B2\nper 10⁵ beam neutrons'); ax[0].legend(frameon=False,fontsize=8.5,loc='upper left'); fg.tight_layout(); fg.savefig('fig_time.png',dpi=150)
r=pd.DataFrame(rows); r.to_csv('missing.csv',index=False); print(r.round(2).to_string()); print(r.groupby('per')[['data','g4','edge','missing']].sum())
q=pd.read_csv('coint.csv'); L=pd.read_csv('liq.csv'); tc=np.array([1.7,4.2,8.1,14.8]); fg,ax=plt.subplots(1,3,figsize=(10.5,3.7)); col=dict(none='#6b7280',B4C='#1baf7a',**{'3He':'#d1495b'})
for j,p in enumerate(NM):
    f=1+.05*(j-1)
    for a,g in((0,'same'),(1,'other')):
        d=q[(q.src=='data')&(q.per==p)&(q.g==g)&(q.cl=='hard')].sort_values('t0'); ax[a].errorbar(tc*f,100*d.share,100*d.err,fmt='o-',lw=.8,ms=4,color=col[p],label=NM[p])
    k=L[(L.per==p)&(L.th==30)].groupby('t0')[['n','on','off']].sum()
    if len(k): ax[2].errorbar(tc*f,100*(k.on-k.off)/(k.n-k.off),100*np.sqrt(k.on+k.off/4)/k.n,fmt='o-',lw=.8,ms=4,color=col[p],label=NM[p])
for a,g in((0,'same'),(1,'other')):
    m=q[(q.src=='G4')&(q.g==g)&(q.cl=='hard')]; w=1/m.err.clip(.001)**2; v=(m.share*m.n).sum()/m.n.sum(); e=np.sqrt((m.err**2*m.n**2).sum())/m.n.sum(); ax[a].axhspan(100*(v-e),100*(v+e),color='#2a78d6',alpha=.2,lw=0,label='Geant4, all targets and times'); print(g,'G4 mean %.4f+-%.4f'%(v,e))
for a,t in zip(ax,('other bar of the same arm','a bar of another arm','liquid behind the bar')): a.set(title=t,xlabel='time since the flash [ms]',xscale='log',ylim=(0,None)); a.set_xticks([1,2,5,10,20]); a.set_xticklabels([1,2,5,10,20]); a.minorticks_off()
ax[0].set_ylabel('share of the 3–7 MeV pulses\nwith a second pulse [%]'); ax[0].legend(frameon=False,fontsize=8.5,loc='lower left'); fg.tight_layout(); fg.savefig('fig_topology.png',dpi=150)
