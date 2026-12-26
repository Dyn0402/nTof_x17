"""height2.py -- final form of height.py: entry height inside the plastic (|y| < 150 mm), birth profile exp(y ln t / 240 mm), t = top/bottom fifth of the 300 mm plastic; cosmics (beam-off crossers, downward by their line) subtracted; run halves.  -> height2.csv, fig_height.png"""
import numpy as np,pandas as pd,re
src=open('height.py').read(); exec(src[:src.index('for e,x,sg')].split('"""',2)[2]); b=np.arange(-150,151,37.5); x=(b[1:]+b[:-1])/2
c=o[o.s_A.notna()&o.s_C.notna()&(o.wA>20)&(o.wC>25)&(o.PA>.65)&(o.PC>.65)]; nsub=o['sub'].nunique(); scale=LT/(nsub*300.6)*.93
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; f,ax=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True); O=[]
def cy(d,e): t=.5*(d.d_y_A/d.d_z_A+d.d_y_C/d.d_z_C); a=e; y0,z0=d['ya_'+a],0; return d['yc_'+a]+t*(420 if e=='A' else -420),t
for a_,(e,sg) in zip(ax,(('A',-1),('C',1))):
    own=J.ownA|J.ownC; d=J[J.cross&own&(J['T']*sg>.6)&(J.pmvA>.65*np.mean(K['A']))&(J.pmvC>.65*np.mean(K['C']))&(J.sl.abs()<200)]; y,t=cy(c,e); k=(t>0) if e=='A' else (t<0); hc=np.histogram(y[k],b)[0]
    z=s[(np.sign(s.vtx_zA)==(1 if e=='A' else -1))&(s.wall_bar_eVA>.24e6)&(s.wall_bar_eVC>.24e6)&(s.plas_bar_eVA>.65e6)&(s.plas_bar_eVC>.65e6)]; z=z[(z.plas_bar_eVA>2.8e6)|(z.plas_bar_eVC>2.8e6)]; ys=ye(z,e); W=z['wt'+e]
    for h in('all','even','odd'):
        q=d if h=='all' else d[(d.runA//2)%2==(h=='odd')]; fr=len(q)/len(d); n=np.histogram(ye(q,e),b)[0]; net=n-hc*scale*fr; er=np.sqrt(n+(scale*fr)**2*np.maximum(hc,1)); T=np.linspace(-2,2.5,181); C=[]
        for l in T:
            w=np.histogram(ys,b,weights=W*np.exp(ys*l/240))[0]; w2=np.histogram(ys,b,weights=(W*np.exp(ys*l/240))**2)[0]; V=er**2+w2*(net.sum()/w.sum())**2; m=w/w.sum()*net.sum(); C.append(((net-m)**2/V).sum())
        C=np.array(C); i=C.argmin(); ok=T[C<C.min()+max(1,C.min()/6)]; r=dict(entry=e,half=h,n=n.sum(),cosmics=hc.sum()*scale*fr,ratio=np.exp(T[i]),lo=np.exp(ok[0]),hi=np.exp(ok[-1]),chi2=C[i],chi2_flat=C[abs(T).argmin()],chi2_35=C[abs(T-np.log(3.5)).argmin()],dof=6); O.append(r)
        if h=='all':
            a_.errorbar(x,net,er,fmt='o',color='#222',label='late crossers, cosmics subtracted')
            for l,cc,lb in((0,'#2a6fbb','12B born evenly in the plastic'),(np.log(3.5),'#d9741a','neutrons scattered from the capsule (top/bottom 3.5)')): w=np.histogram(ys,b,weights=W*np.exp(ys*l/240))[0]; a_.step(np.r_[b[0],b[1:]],np.r_[w[0],w]/w.sum()*net.sum(),color=cc,label=lb)
    a_.set_title(f'entry through arm {e}'); a_.set_xlabel('height at the entry plastic [mm]')
ax[0].set_ylabel('crossing particles per 37.5 mm'); ax[0].set_ylim(0); ax[0].legend(fontsize=8.5,loc='lower center'); f.tight_layout(); f.savefig('fig_height.png'); O=pd.DataFrame(O); O.round(3).to_csv('height2.csv',index=False); print(O.round(2).to_string())
