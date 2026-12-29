"""shape2.py -- robustness of the time result: hydrogen shapes of bars, liquid, wall and the delayed beam, for h(t) from four forms of the extra source, and on two halves of the arms -> shape2.csv, fig_moder.png"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('place.py').read())
R=[]
def two(src,use,arms=None):
    a_=tfit(src); o={}
    for p in use:
        a=a_[p]; h=a[:,9]; eh=np.sqrt(a[:,1]**2+a[:,5]**2)/a[:,2]; q=O['hard',p]
        if arms is not None:
            I=[i for i,b in enumerate(BARS) if b[0] in arms]; f=lambda k,i=0:Z[k][i][I][:,:,8:24].sum((0,2)); E='E_3He' if p=='3He' else 'E_none'; D=Z[f'D_{p}_0'][I][:,:,8:24].sum((0,2)); q=dict(g=f(f'N_{p}'),e=f(E),v=Z[f'V_{p}_0'][I][:,:,8:24].sum((0,2))+f(f'N_{p}',1)+f(E,1),dg=(Z[f'D_{p}_p']-Z[f'D_{p}_m'])[I][:,:,8:24].sum((0,2))/4*2.5); q['m']=D-q['g']-q['e']
        o[p]=(q['m']+q['g']*(1-h/np.average(h,weights=1/eh**2)),np.linalg.inv(np.diag(q['v']+(.05*q['g'])**2+(q['g']*eh)**2+(.2*q['e'])**2)+np.outer(q['dg'],q['dg'])))
    return o
S_={'bars H':SHP['bars: scintillator','H'],'liquid H':SHP['liquid: scintillator','H'],'wall H':SHP['wall','H'],'wall other':SHP['wall','other'],'frame':SHP['frame','other'],'concrete':SHP['hall: concrete','other'],'beam':[SH[0]]*3,'beam .2 ms':[SH[.2]]*3}
for src in('Fe','Cu','Cl','mix'):
    for ar in(None,'AC','BD'):
        o=two(src,PER,ar)
        for nm,s in S_.items():
            r=dict(src=src,arms=ar or 'all',shape=nm); 
            for i,p in enumerate(PER):
                if s[i].sum()==0: continue
                m,I=o[p]; a=(s[i]@I@m)/(s[i]@I@s[i]); r[p]=(m-a*s[i])@I@(m-a*s[i]); r['a_'+p]=a*s[i].sum()
            r['sum B4C+3He']=r['B4C']+r['3He']; r['sum']=r['sum B4C+3He']+r.get('none',np.nan); R.append(r)
R=pd.DataFrame(R); R.to_csv('shape2.csv',index=False); print(R.pivot(index=['src','arms'],columns='shape',values='sum').round(0).to_string()); print(R.pivot(index=['src','arms'],columns='shape',values='sum B4C+3He').round(0).to_string()); print(R[(R.arms=='all')&(R['shape']=='bars H')].round(1).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5})
fg,ax=plt.subplots(1,3,figsize=(13,4)); o=two('Fe',PER); tc=np.sqrt(T[1:]*T[:-1]); fl_=SH[0]/1e5
i=2; p='3He'; m,I=o[p]; e=np.sqrt(np.diag(np.linalg.inv(I))); ax[0].errorbar(tc,m/fl_,e/fl_,fmt='ko',label='missing, Geant4 follows the measured hydrogen'); q=O['hard',p]; ax[0].plot(tc*1.04,q['m']/fl_,'o',mfc='w',color='grey',label='missing, Geant4 as it is')
for nm,c in(('bars H','tab:blue'),('beam .2 ms','tab:red'),('wall H','tab:green')): s=S_[nm][i]; a=(s@I@m)/(s@I@s); ax[0].plot(tc,a*s/fl_,color=c,label={'bars H':'hydrogen captures in the bars','beam .2 ms':'beam, delayed .2 ms','wall H':'hydrogen captures in the walls'}[nm])
ax[0].set(xscale='log',xlabel='time after the flash (ms)',ylabel='pulses 3-7 MeV per 1e5 beam neutrons',title='3He: time shape',ylim=(0,30)); ax[0].legend(fontsize=8)
c=S.c; d=Z['D_3He_0'].sum((0,1)); h,n_,e_=[Z[k][0].sum((0,1)) for k in('H_3He','N_3He','E_3He')]; Rf,_,_=S.fit('Fe'); hh,k=Rf.x[4],Rf.x[5]; x=F.tmpl('Fe')*(n_[8:24].sum()/F.tmpl('Fe')[8:24].sum()); ax[1].step(c,d,where='mid',color='k',label='data'); ax[1].step(c,h+n_+e_,where='mid',color='tab:blue',label='Geant4'); ax[1].step(c,k*x,where='mid',color='tab:red',label='extra source (iron shape)'); ax[1].step(c,h*hh,where='mid',color='tab:cyan',ls='--',label=f'hydrogen x {hh:.2f}'); ax[1].axvspan(1.75,2.5,color='.9'); ax[1].set(yscale='log',xlim=(1,9),ylim=(3,2e3),xlabel='energy in the bar (MeV)',ylabel='pulses per 7e12 p and .25 MeV',title='3He: the step at 2 MeV'); ax[1].legend(fontsize=8)
t=pd.concat([pd.read_csv('../hard/topo.csv'),pd.read_csv('topo2.csv')]).set_index('src')
for s,l,cc in(('f_bar','Fe on bars','tab:red'),('u_bar','Cu on bars','tab:orange'),('c_bar','Cl on bars','tab:pink'),('f_wall','Fe on walls','tab:green'),('c_wall','Cl on walls','tab:olive'),('f_ls','Fe on liquid cells','tab:purple'),('f_world','Fe all round','tab:blue'),('u_world','Cu all round','tab:cyan')): ax[2].errorbar(t.P[s],100*t.same[s],100*t.esame[s],t.eP[s],'o',color=cc,label=l)
ax[2].errorbar(.148,1.45,.17,.009,'ks',ms=8,label='missing, 3He'); ax[2].set(xlabel='share with a wall pulse',ylabel='other bar of the arm fires too (%)',title='3He: where the photons come from'); ax[2].legend(fontsize=8); plt.tight_layout(); plt.savefig('fig_moder.png',dpi=130)
