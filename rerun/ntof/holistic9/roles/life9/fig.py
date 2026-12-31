import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, csv
import c1
f,ax=plt.subplots(1,3,figsize=(15,4.4)); t=np.array(c1.TT,float); tm=(t[1:]+t[:-1])/2; rows=[]
for E,c in (((3.3,4.5),'#888'),((5.9,7.5),'#2a78d6'),((8.5,10.),'#d1495b')):
    r,e,_=c1.ratio(4,E); ax[0].errorbar(tm,100*r,100*e,fmt='o-',c=c,ms=4,label=f'{E[0]}-{E[1]} MeV'); rows+=[('C1ratio',*E,a,b,d) for a,b,d in zip(tm,r,e)]
ax[0].axhline(0,c='k',lw=.7); ax[0].set(xlabel='time since the flash [ms]',ylabel='C1 / six other bars, change [%]',title='Bar C1 loses large pulses early and gains them late'); ax[0].legend()
L=[(0,1.65,.02,1.65),(1.0,3.33,.18,3.22),(2.0,4.00,.26,4.18),(3.0,5.31,.32,5.00),(4.0,5.20,.49,5.74)]; L=np.array(L)
ax[1].errorbar(L[:,0],L[:,1],L[:,2],fmt='o',c='#2a78d6',label='windows without protons'); ax[1].plot(L[:,0],L[:,3],c='#d1495b',label='fitted activities'); ax[1].axvline(1.51,ls=':',c='#888'); ax[1].axvline(3.89,ls='--',c='#888'); ax[1].text(1.5,1.7,' mean of the\n empty windows',fontsize=8); ax[1].text(3.85,1.7,'beam windows ',ha='right',fontsize=8); ax[1].set(xlabel='protons of the last seconds (8.5 s half-life) [7e12]',ylabel='low-energy pairs [Hz]',title='The level under the pairs was too low'); ax[1].legend()
rows+=[('pairs',a,'',b,c,d) for a,b,c,d in L]
C=json.load(open('checks.json')); F=json.load(open('final.json')); K=['from 16 ms','from 20 ms','from 25 ms','from 32 ms','arm A own constants','arm B own constants','arm C own constants','arm D own constants','dedicated','parasitic','without C1','main (5.1, 7.5)']; l2=np.log(2)
for i,k in enumerate(K): v=(F['tau']+C[k][0])*l2; ax[2].errorbar(v,-i,xerr=C[k][1]*l2,fmt='o',c='#2a78d6',ms=4); rows.append(('check',k,'',v,C[k][1]*l2,''))
ax[2].set_yticks([-i for i in range(len(K))],[k.replace(' own constants','') for k in K]); ax[2].axvline(20.20,c='k',lw=.8); ax[2].axvspan(20.29,20.75,color='#2a78d6',alpha=.12); ax[2].set(xlabel='half-life [ms]; line: evaluated 20.20',title='Checks of the new fit'); f.tight_layout(); f.savefig('fig1.png',dpi=110)
csv.writer(open('fig1.csv','w')).writerows([('what','a','b','x','v_or_e','e_or_model')]+rows)
