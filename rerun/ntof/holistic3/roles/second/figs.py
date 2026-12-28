"""figs.py -- figures of FINDINGS.txt from the csv tables"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from lib2 import *
plt.rcParams.update({'font.size':10.5,'axes.edgecolor':'#888','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','axes.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'figure.dpi':150}); CD,CS='#1f5fa8','#e0803a'
c0,c1=pd.read_csv('comp_0.csv'),pd.read_csv('comp_1.csv'); m=c0.copy(); m['data']=(c0.data+c1.data)/2; m['err']=np.hypot(c0.err,c1.err)/2
def step(ax,z,k=1,col=CS,**q): e=np.r_[z.lo,z.hi.iloc[-1]]; ax.stairs(z.sim*k,e,color=col,**q); ax.fill_between(np.repeat(e,2)[1:-1],np.repeat((z.sim-z.sim_err)*k,2),np.repeat((z.sim+z.sim_err)*k,2),color=col,alpha=.18,lw=0)
f,ax=plt.subplots(1,2,figsize=(8.4,3.9),sharey=True)
for x,a in zip(ax,'AC'):
    z=m[(m.arm==a)&(m['var']=='sep')]; step(x,z,lw=1.6,label='12B simulation'); k=(z.data.sum()/z.sim.sum()); x.stairs(z.sim*k,np.r_[z.lo,z.hi.iloc[-1]],color=CS,ls=':',label=f'the same x {k:.2f}'); x.errorbar((z.lo+z.hi)/2,z.data,z.err,fmt='o',ms=4,color=CD,label='data, random tracks subtracted'); x.set_title(f'Chamber {a}'); x.set_xlabel('Distance between the two tracks at the mesh (mm)')
ax[0].set_ylabel('Second tracks per 100,000 events and bin'); ax[0].legend(fontsize=9,loc='upper left'); ax[0].set_ylim(0,125); f.tight_layout(); f.savefig('fig_separation.png'); plt.close(f)
u=pd.read_csv('mu_comp.csv'); f,ax=plt.subplots(1,2,figsize=(8.4,3.9),sharey=True)
for x,a in zip(ax,'AC'): z=u[(u.arm==a)&(u['var']=='sep')]; step(x,z,lw=1.6,label='simulated muons (no showers)'); x.errorbar((z.lo+z.hi)/2,z.data,z.err,fmt='o',ms=4,color=CD,label='beam-off data'); x.set_title(f'Chamber {a}, cosmic muons'); x.set_xlabel('Distance between the two tracks at the mesh (mm)')
ax[0].set_ylabel('Second tracks per 100,000 events and bin'); ax[0].legend(fontsize=9); ax[0].set_ylim(0,620); f.tight_layout(); f.savefig('fig_muons.png'); plt.close(f)
L=dict(tm2=('largest slope of the second track',),same_g=('0 = other, 1 = same wall group',),q1=('charge of the stronger track / local median',),q2=('charge of the weaker track / local median',),point2=('second track misses the capsule by (mm)',),zc=('lines meet at depth (mm)',)); f,ax=plt.subplots(2,3,figsize=(10,6.2),sharey=True)
for x,(v,(t,)) in zip(ax.flat,L.items()):
    for a,c,o in (('A',CD,-.1),('C','#b03a5b',.1)): z=m[(m.arm==a)&(m['var']==v)].reset_index(drop=True); z=z[z.sim>2]; r=z.data/z.sim; x.errorbar(z.index+o,r,r*np.hypot(z.err/z.data,z.sim_err/z.sim),fmt='o',ms=4,color=c,label=f'chamber {a}')
    z=m[(m.arm=='A')&(m['var']==v)].reset_index(drop=True); lab=[('no meeting' if v=='zc' and i==0 else f'{l:g}-{h:g}' if h<900 else f'> {l:g}') for i,(l,h) in enumerate(zip(z.lo,z.hi))]; x.set_xticks(range(len(z)),lab,rotation=40,ha='right',fontsize=8); x.axhline(1.31,color='#999',ls=':'); x.axhline(1,color='#ccc'); x.set_title(t,fontsize=10); x.set_ylim(0,4.2)
ax[0,0].legend(fontsize=9); [x.set_ylabel('data / simulation') for x in ax[:,0]]; f.tight_layout(); f.savefig('fig_classes.png'); plt.close(f)
g=pd.read_csv('ene.csv'); f,ax=plt.subplots(1,2,figsize=(8.4,3.9),sharey=True)
for x,a in zip(ax,'AC'):
    z=g[(g.arm==a)&g['var'].str.startswith('plastic')]; k=z.data.sum()/z.truth.sum(); x.stairs(z.truth*k,np.arange(8)+.5,color=CS,label='12B simulation, scaled to the data'); x.errorbar(z.bin+1,z.data,z.err,fmt='o',ms=4,color=CD,label='data'); x.set_title(f'Chamber {a}'); x.set_xlabel('Plastic amplitude, sevenths of the events (1 = low)',fontsize=9); x.set_ylim(0,560)
ax[0].set_ylabel('Second tracks per 100,000 events of the bin'); ax[0].legend(fontsize=9); f.tight_layout(); f.savefig('fig_energy.png')
