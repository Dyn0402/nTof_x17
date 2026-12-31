import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt,csv
from lib import *
b=[idx(HL['Li']),idx(HL['Al']),idx(HL['m18']),idx(HL['Mn'])]; y=Yw(.3,2); TS=[2,3,4,5,6.35,7.13,8,9,11,13.8,18,24.6,35]
R={}
for nm,G in(('constant per run',run),('one constant',None)):
    d=np.array([fit(y[OK],np.stack([idx(T)]+b,1)[OK],G[OK] if G is not None else None)[2] for T in TS]); R[nm]=d-d.min()
f,a=plt.subplots(1,2,figsize=(11,4)); 
for k,v in R.items(): a[0].plot(TS,v,'o-',label=k)
a[0].set_xscale('log'); a[0].set_ylim(0,60); a[0].set_xticks([2,4,7.13,11,20,35]); a[0].set_xticklabels(['2','4','7.1 (16N)','11','20','35']); a[0].set_xlabel('half-life of the short part [s]'); a[0].set_ylabel('deviance above the minimum'); a[0].legend(); a[0].set_title('Walls 0.3-2 MeV, full proton log')
lab=['DAQ list\nshort split','full log\nshort split','full log\nboth split','random windows\nboth split']; D=([156,182,215,363],[34,26,27,65]); P_=([397,315,217,64],[67,48,56,109]); v,e=(D,P_); x=np.arange(4); a[1].errorbar(x-.08,*D,fmt='o',label='dedicated'); a[1].errorbar(x+.08,*P_,fmt='s',label='parasitic'); a[1].legend(); a[1].set_xticks(x); a[1].set_xticklabels(lab,fontsize=8); a[1].set_ylim(0,520); a[1].set_ylabel('short part, pulses per 7e12 protons'); a[1].set_title('Per proton, by pulse type (constant per run)')
plt.tight_layout(); plt.savefig('fig1_short.png',dpi=130); w=csv.writer(open('fig1_short.csv','w')); w.writerow(['T12_s']+list(R)); [w.writerow([t]+[round(R[k][i],1) for k in R]) for i,t in enumerate(TS)]; [w.writerow([l.replace(chr(10),' '),'ded',D[0][i],D[1][i],'par',P_[0][i],P_[1][i]]) for i,l in enumerate(lab)]
