"""numbers behind the figures: final.json, gain_time.csv, gain_fold.csv ; figures"""
exec(open('t4.py').read().split("if __name__")[0]); O=json.load(open('fit.json')); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=pd.read_parquet('pulses.parquet').unix_ts.values; r=pd.read_parquet('r.parquet',columns=['arm','smp','u','r']); L=[]; F=[]; mod={}
g=np.diff(P); st=np.where((g>1.3*3600)&(P[:-1]>1.78513e9))[0]; S0,E0=P[st],P[st+1]; long=(E0-S0)>4*3600
for a in 'ACD':
    c=O[a]['c']; q=-c[-1]*S(O[a]['k'],O[a]['T']); mod[a]=q; d=r[r.arm==a].copy(); env=sum(x*np.interp(d.u,U,E[n].values) for x,n in zip(c[2:5],C)); d['g']=d.r-env-np.where(d.smp=='off',c[0],c[1]); d['m']=np.interp(d.u,U,q); s={k:(z.g.quantile(.84)-z.g.quantile(.16))/2 for k,z in d.groupby('smp')}
    for sm,z in d.groupby('smp'):
        h=z.groupby((z.u//3600).astype(int)); t=pd.DataFrame(dict(u=h.u.mean(),g=h.g.median(),m=h.m.mean(),n=h.size())); t['e']=1.3*s[sm]/np.sqrt(t.n); t=t[t.n>120]; t['arm']=a; t['smp']=sm; L.append(t.reset_index(drop=True))
    # folded: long pauses (muons after stop), electrons after the restart of pauses > 4 h
    for sm,T0,ed in (('off',S0[long],[0,.25,.5,1,1.5,2,3,4,5,6,8,10,12,15,18,22.5]),('on',E0[long],[0,.17,.33,.5,.75,1,1.5,2,3,4,6,8,11,15])):
        z=d[d.smp==sm]; i=np.searchsorted(T0,z.u.values+5)-1; h=np.where(i>=0,(z.u.values-T0[np.clip(i,0,None)])/3600,-1)
        nxt=np.searchsorted(S0,z.u.values)-1; prev=S0[np.clip(nxt,0,None)] # for electrons: exclude later pauses
        ok=(h>=0) if sm=='off' else ((h>=0)&(prev<=T0[np.clip(i,0,None)]))
        if sm=='off': ok&=(z.u.values<E0[long][np.clip(i,0,None)])
        for lo,hi in zip(ed[:-1],ed[1:]):
            k=ok&(h>=lo)&(h<hi)
            if k.sum()>150: F.append(dict(arm=a,smp=sm,h=float(h[k].mean()),lo=lo,hi=hi,g=float(z.g[k].median()),e=float(1.3*s[sm]/np.sqrt(k.sum())),m=float(z.m[k].mean()),n=int(k.sum())))
L=pd.concat(L); F=pd.DataFrame(F); L.round(4).to_csv('gain_time.csv',index=False); F.round(4).to_csv('gain_fold.csv',index=False)
pd.DataFrame({'u':U}|mod).iloc[::60].round(4).to_csv('gain_model.csv',index=False)
col=dict(A='#2a78d6',C='#c2571a',D='#3a8a4d'); lt=lambda u:pd.to_datetime(np.asarray(u)+7200,unit='s'); pc=lambda x:100*(np.exp(x)-1)
fig,ax=plt.subplots(3,1,figsize=(13,8.5),sharex=True); k=(U>1785.13e6)&(U<1786.35e6); offm=k&(filt(.02)<.02)
for x,a in zip(ax,'ACD'):
    x.fill_between(lt(U[k]),-32,8,where=(filt(.05)<.05)[k],color='#e9e9e4',lw=0,label='beam off')
    for sm,mk,lb in(('on','.','¹²B electrons (beam on)'),('off','s','muons (beam off)')): z=L[(L.arm==a)&(L.smp==sm)]; x.errorbar(lt(z.u),pc(z.g),100*z.e,fmt=mk,ms=4,lw=.8,color=col[a] if sm=='on' else '#222',label=lb)
    x.plot(lt(U[k]),pc(mod[a][k]),color='#b3261e',lw=1.3,label='model driven by the protons'); x.set_ylim(-32,8); x.set_ylabel('gain change [%]'); x.set_title(f'Chamber {a}',loc='left',fontsize=11)
ax[0].legend(ncol=4,fontsize=9,loc='upper right'); ax[2].set_xlabel('local time, 2026'); fig.suptitle('Gain of the chambers against a fully rested chamber (1 h bins, pressure and hall temperature removed)'); fig.tight_layout(); fig.savefig('fig_gain_time.png',dpi=120)
fig,ax=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
for x,sm,t in zip(ax,('off','on'),('Hours after the beam stops (muons, 4 pauses of 5–22 h)','Hours after the beam is back (¹²B electrons)')):
    for j,a in enumerate('ACD'): z=F[(F.arm==a)&(F.smp==sm)]; x.errorbar(z.h*(1+.02*j),pc(z.g),100*z.e,fmt='o',ms=4,color=col[a],label=a); x.plot(z.h,pc(z.m),color=col[a],lw=1.2)
    x.set_xlabel(t); x.grid(alpha=.3)
ax[0].set_ylabel('gain change [%]'); ax[0].legend(title='points: data, lines: model'); fig.tight_layout(); fig.savefig('fig_gain_fold.png',dpi=120)
T=json.load(open('spot.json')); fig,ax=plt.subplots(figsize=(12,4.2))
for j,a in enumerate('ACD'):
    z=T[a]; n=np.array(z['n'])>9000; t=np.array(z['t'])[n]; ax.errorbar(lt(t+j*3000),np.array(z['m'])[n],np.array(z['e'])[n],fmt='o',ms=4,color=col[a],label=f'{a} ({"x" if a!="D" else "z"})')
ax.axhline(0,color='#999',lw=.8); ax.legend(); ax.set_ylabel('centre of the ¹²B image − mean [mm]'); fig.tight_layout(); fig.savefig('fig_spot.png',dpi=120)
print(F.pivot_table(index=['smp','lo'],columns='arm',values=['g','m']).round(3).to_string())
for a in 'ACD': z=F[F.arm==a]; print(a,'fold chi2',round((((z.g-z.m)/z.e)**2).sum(),1),len(z))
