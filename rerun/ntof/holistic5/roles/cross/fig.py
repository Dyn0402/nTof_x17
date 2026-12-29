"""fig.py -- fig_cross.png: late crossing electrons away from the capsule, data against the old aim-box sample and the full source. fig_classes.png: pair classes, seen against expected."""
import sys,io; sys.argv=['x','20','200']; from contextlib import redirect_stdout
with redirect_stdout(io.StringIO()): exec(open('cmp.py').read())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
from wts import weights; W=weights(S,fr=(.62,.265,.35))['26-76']; old=np.where(S.part=='in',S.w0*spec(S['T'].to_numpy(),F12[2]),0.); BL,GR='#1f5fa8','#b0713a'
f,ax=plt.subplots(1,4,figsize=(14,3.7)); x=D[D.inn&(D.w==2)]; u=D[D.off&(D.w==2)]; nc=len(off)*LIVE[2]/BOFF
def pan(a,E,dx,du,dc,sx,lab,ks=None):
    n=np.histogram(dx,E)[0].astype(float); c=np.histogram(dc,E)[0]*nc/len(dc); y=n-np.histogram(du,E)[0]*16/450-c; e=np.sqrt(np.maximum(n,1)); m=(E[1:]+E[:-1])/2; tot=y.sum(); a.errorbar(m,y/tot,e/tot,fmt='ko',ms=4,label='data, 26-76 ms')
    for w,co,nm,ls in ((old,GR,'simulation before (aimed at the capsule)','--'),(W,BL,'simulation now (all directions)','-')): h=np.histogram(sx,E,weights=w)[0]; a.stairs(h/h.sum(),E,color=co,ls=ls,lw=1.8,label=nm)
    a.set_xlabel(lab)
A=lambda z,i:(z['d_x'+i]/z['d_z'+i]); kx=lambda z:1e3*(A(z,'2')-A(z,'1')).abs(); E=np.array([0,30,60,90,120,160,200,260,330,420,520.])
pan(ax[0],E,kx(x),kx(u),kx(off),1e3*(S.tx2-S.tx1).abs(),'kink, horizontal view [mrad]'); pan(ax[1],np.array([0,.65,1.6,2.6,3.5,4.5,5.5,6.5,8,10.]),x.pE_in,u.pE_in,T.pE_in,S.pE_in,'energy in the entry plastic [MeV]'); pan(ax[2],np.array([0,.65,1.6,2.6,3.5,4.5,5.5,6.5,8,10.]),x.pE_out,u.pE_out,T.pE_out,S.pE_out,'energy in the exit plastic [MeV]')
ys=lambda z:np.where(z.trig_in,z.p0_y1+(332-z.p0_z1.abs())*z.d_y1/z.d_z1.abs(),z.p0_y2+(332-z.p0_z2.abs())*z.d_y2/z.d_z2.abs()); yo=np.maximum(off.p0_y1+(332-239.6)*off.d_y1/off.d_z1.abs(),off.p0_y2+(332-239.6)*off.d_y2/off.d_z2.abs())
sy=lambda i:(S['gy'+i]+(332-S['gz'+i].abs())*S['ty'+i]*np.sign(S['gz'+i])).to_numpy(); pan(ax[3],np.array([-250,-150,-100,-50,0,50,100,150,250.]),ys(x),ys(u),yo,np.where(S.trig_in,sy('1'),sy('2')),'height at the entry wall [mm]')
ax[0].set_ylabel('share of the lines per bin'); hh,ll=ax[0].get_legend_handles_labels(); f.tight_layout(rect=(0,0,1,.92)); f.legend(hh,ll,loc='upper center',ncol=3,frameon=False,fontsize=9); f.savefig('fig_cross.png',dpi=140)
O=pd.read_csv('pred_open.csv'); q=O[O['var'].str.startswith('main')]; o=O[O['var']=='OLD: aim box, s 43']; nm={'std_reg_in':'A-C region','std_abv_in':'above 164.5 deg','height_reg_in':'height only','doca_reg_in':'doca only','tail':'side band 100-150','std_reg_out':'region, 20-60 mm','height_reg_out':'height only, 20-60 mm','doca_reg_out':'doca only, 20-60 mm'}
f,ax=plt.subplots(figsize=(9,4.2)); i=0; t=[]
for c,n in nm.items():
    for w in ('8-26','26-76'):
        a=q[(q.cls==c)&(q.win==w)].iloc[0]; b=o[(o.cls==c)&(o.win==w)].iloc[0]; e=np.hypot(a.e_sim,a.cross*a.norm_rel); ax.errorbar(i,a.data/a.exp,np.sqrt(max(a.data,1))/a.exp,fmt='ko' if w=='8-26' else 'ks',mfc='k' if w=='8-26' else 'w'); ax.bar(i,2*e/a.exp,bottom=1-e/a.exp,color=BL,alpha=.3,width=.8); ax.text(i,-.28,f'{a.data}\n{a.exp:.1f}',ha='center',fontsize=7.5); t.append(n if w=='8-26' else ''); i+=1
ax.axhline(1,color=BL,lw=1); ax.set_ylim(-.35,2.6); ax.set_xticks(range(0,i,2),[x for x in t if x],rotation=25,ha='left' if 0 else 'right'); ax.set_ylabel('seen / expected'); ax.set_title('Full circles 8-26 ms, open squares 26-76 ms; numbers: seen, expected; band: error of the expectation',fontsize=9,loc='left'); f.tight_layout(); f.savefig('fig_classes.png',dpi=140)
