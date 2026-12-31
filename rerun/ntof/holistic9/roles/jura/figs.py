import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=json.load(open('cells.json')); E,W=np.array(d['E']),np.array(d['W']); eb=np.array(d['EB']); x=(eb[1:]+eb[:-1])/2; nm=['289-298','277-289','265-277','253-265','244-253'][:5]
f,a=plt.subplots(1,5,figsize=(17,3.8),sharey=True)
for i in range(5):
    r=W[i]/E[i]; e=r*np.sqrt(1/W[i]+1/E[i]); a[i].errorbar(x,r,e,fmt='o',c='k',label='measured'); a[i].plot(x,d['ratio_real'][i],c='C3',label='Jura + soil + floor'); a[i].plot(x,d['ratio_soil'][i],'--',c='C0',label='soil + free height offset, no mountain'); a[i].set(title='west azimuth %s deg'%nm[i],xlabel='elevation [deg]',ylim=(0,1.5)); a[i].grid(alpha=.3)
a[0].set_ylabel('muons from west / from east, same slopes'); a[0].legend(fontsize=7); plt.tight_layout(); plt.savefig('fig1_ratio.png',dpi=100); plt.close()
m=json.load(open('map.json')); w,e=np.array(m['W']),np.array(m['E']); s=d['sky']; f,a=plt.subplots(figsize=(8,5)); h=a.pcolormesh(m['az'],m['el'],(w/e).T,cmap='viridis',vmin=0,vmax=1.2); plt.colorbar(h,label='west / east'); a.plot(s['az'],s['el'],'r',lw=2.5,label='skyline (height model)'); a.set(xlim=(242,302),ylim=(0,20),xlabel='azimuth from north [deg]',ylabel='elevation [deg]',title='Beam-off A-C muons, west over east'); a.legend(); plt.tight_layout(); plt.savefig('fig2_map.png',dpi=100)
