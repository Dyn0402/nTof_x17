"""mixs.py -- short part against the sum of what INCL / Binary make in the capsule and its hanger (fast_*.log), shapes from sim/; figure"""
from tm import *
import json
T={k:(v[0][:41],v[1][:41]) for k,v in load().items()}; y,e=data('8',0); s=lambda p:SL[p]
MX={'INCL':dict(bp_cap=1392+20,bp_coil=61,f_al=328+41,n_al=205+40,n_cap=20,c10_cap=20),'Binary, isomer share .47':dict(bp_cap=2307*.47+82+109,bp_coil=218*.47+27,f_al=27,n_cap=55,c10_cap=109)}; F={}
for k,m in MX.items():
    f=sum(T[q][0]*n for q,n in m.items()); F[k]=f; p={q:round(T[q][0][s('w')][1:10].sum()*n,1) for q,n in m.items()}; ix=np.r_[np.r_[s('w')],np.r_[s('b')],np.r_[s('c')],np.r_[s('y')]]; a=(y*f/e**2)[ix].sum()/(f*f/e**2)[ix].sum(); print(k,'walls .3-2: %.0f'%f[s('w')][1:10].sum(),p,'bars .5-3 %.0f, 3-9 %.1f'%(f[s('b')][:6].sum(),f[s('b')][6:].sum()),'| free scale %.2f+-%.2f'%(a,1/np.sqrt((f*f/e**2)[ix].sum())),'chi2 scaled',{q:round((((y-a*f)/e)[s(q)]**2).sum(),1) for q in 'wbcy'},'unscaled',{q:round((((y-f)/e)[s(q)]**2).sum(),1) for q in 'wbcy'})
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as P
    fig,ax=P.subplots(1,3,figsize=(16,4.7)); c=(eY[1:]+eY[:-1])/2; d=np.diff(eY); yy,ee=y[s('y')],e[s('y')]; N=yy.sum()
    ax[0].errorbar(c,yy/d*10,ee/d*10,d/2,fmt='ko',label='short part, data')
    for k,l,co in(('bp_cap','β⁺ of 3 MeV made in the capsule','C0'),('g613','6.1 MeV photons coming up the beam pipe','C3'),('bp_plate','β⁺ made in the support plates','C2')): h=T[k][0][s('y')]; ax[0].stairs(h/h.sum()*N/d*10,eY,color=co,lw=2,label=l)
    ax[0].set(xlabel='height along the wall [mm], 0 = middle',ylabel='pulses per 10 mm (0.4–2 MeV)',title='Height rules out photons from below',ylim=(0,8.5)); ax[0].legend(fontsize=8,loc='upper left')
    d=np.diff(eW); c=(eW[1:]+eW[:-1])/2; ax[1].errorbar(c,y[s('w')]/d,e[s('w')]/d,d/2,fmt='ko',label='short part, data'); ax[1].stairs(F['INCL'][s('w')]/d,eW,color='C0',lw=2,label='capsule, INCL'); ax[1].stairs(F['Binary, isomer share .47'][s('w')]/d,eW,color='C1',lw=2,label='capsule, Binary, 47 % ²⁶ᵐAl'); ax[1].axhline(0,color='.7',lw=.8); ax[1].set(xlim=(.2,3),xlabel='energy in the walls [MeV]',ylabel='pulses per MeV and 7×10¹² protons',title='Amount depends on the nuclear model'); ax[1].legend(fontsize=8)
    lab=['one factor','plates etc. / rest']; w=[1.00,.08]; 
    r=dict(Support_plates=2.3,Hanger=1.6,Capsule=1.2,Gas_frames=1.1,Posts=1.0,Far_away=0.0); lo=dict(Support_plates=1.95,Hanger=1.47,Capsule=.83,Gas_frames=0.,Posts=.82,Far_away=0.); hi=dict(Support_plates=2.41,Hanger=3.26,Capsule=1.32,Gas_frames=1.09,Posts=2.07,Far_away=.21)
    for i,k in enumerate(r): ax[2].plot([lo[k],hi[k]],[i,i],color='C0',lw=5,alpha=.4); ax[2].plot(r[k],i,'o',color='C0')
    ax[2].axvline(1,color='.5',ls='--'); ax[2].set_yticks(range(len(r)),[k.replace('_',' ') for k in r]); ax[2].invert_yaxis(); ax[2].set(xlabel='²⁸Al, data / Geant4, by place (bar: range over the priors)',title='²⁸Al: more near the walls, less far away')
    P.tight_layout(); P.savefig('fig1_short9.png',dpi=130)
    json.dump(dict(eY=eY.tolist(),eW=eW.tolist(),short_height=yy.tolist(),short_height_err=ee.tolist(),short_walls=y[s('w')].tolist(),short_walls_err=e[s('w')].tolist(),height={k:T[k][0][s('y')].tolist() for k in('bp_cap','g613','g178','bp_plate','bp_wall')},walls={k:v[s('w')].tolist() for k,v in F.items()},al28_place=dict(best=r,lo=lo,hi=hi)),open('fig1_short9.json','w'))
