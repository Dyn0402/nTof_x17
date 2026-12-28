"""figshare.py -- fig_share.png: left the outside share from every constraint, right the decays against the energy cut with and without the sheet"""
import pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False})
f,(a,b)=plt.subplots(1,2,figsize=(10.4,4.2),gridspec_kw=dict(width_ratios=(1.25,1)))
R=[('Runs without target (data only)',.186,.014,.186,.224),('Far tracks, refitted',.157,.0,.150,.170),('Hardware = tracked triggers (A, C)',.17,.02,None,None),('Opposite arms + wall + chamber',.167,.012,None,None),('P(wall), carbon-weighted field',.223,.018,None,None),('P(wall) + chambers from tracks',.265,.02,None,None),('Floor field + scattered (prediction)',.163,0,.096,.163)]
for i,(n,v,e,l,h) in enumerate(R):
    if l: a.plot([l,h],[-i]*2,color='#9cc3e6',lw=7,solid_capstyle='butt',alpha=.7)
    a.errorbar(v,-i,xerr=e if e else None,fmt='o',color='#2a6fbb',capsize=3)
a.axvspan(.15,.26,color='.93',zorder=0); a.set_yticks([-i for i in range(len(R))],[r[0] for r in R]); a.set(xlabel='Share of hardware triggers from ¹²B outside the capsule',xlim=(.05,.32)); 
x=[2.42,3.3,4,5,6]; C=pd.read_csv('cutscan.csv'); k=['d_hw','d_3.3','d_4.0','d_5.0','d_6.0']
for s,c in((.155,'#2a6fbb'),(.25,'#c8553d')): b.plot(x,C[(C.scale=='new')&(C.share==s)&(C.case=='drawn')][k].iloc[0],'o-',color=c,label=f'Without the sheet, share {s}')
b.plot([2.42,3.3,5],[967,1019,1026],'s--',color='.5',label='With the sheet, share 0.154 (superseded)'); b.set(xlabel='Cut on the plastic energy (MeV)',ylabel='¹²B decays per 7×10¹² protons, drawn capsule',ylim=(400,1200)); b.legend(frameon=False,fontsize=8.5); f.tight_layout(); f.savefig('../fig_share.png',dpi=150)
