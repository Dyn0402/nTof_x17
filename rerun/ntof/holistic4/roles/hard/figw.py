"""figw.py -- fig_origin.png: topology of the missing pulses against places and emitters"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); m=pd.read_csv('pmiss.csv'); m=m[(m.t=='all')&(m.edge==1)].set_index('per'); l=pd.read_csv('limit.csv').set_index(['per','g']); t=pd.read_csv('topo.csv').set_index('src'); q=pd.read_csv('coint.csv'); pr=pd.read_csv('preg.csv')
fg,ax=plt.subplots(1,3,figsize=(10.5,4.4),sharey=True); lab=['missing, no target','missing, B₄C','missing, ³He','Geant4: chambers','Geant4: hall','Geant4: frame','Geant4: all captures','chlorine on the bars','chlorine on the walls','chlorine on the chambers','chlorine around the set-up','iron around the set-up']; y=dict(zip(lab,range(len(lab))[::-1]))
def pt(a,n,v,e,c,mk='o'): a.errorbar(v,y[n],xerr=e,fmt=mk,color=c,ms=5)
for p,n in zip(('none','B4C','3He'),lab[:3]):
    pt(ax[0],n,m.P_miss[p],m.e[p],'k')
    for a,g in((ax[1],'same'),(ax[2],'other')): pt(a,n,100*l.missing_share[p,g],100*l.err[p,g],'k')
for r,n in(('chamber',lab[3]),('hall',lab[4]),('frame',lab[5])):
    d=pr[pr.reg==r]; w=d.n/d.n.sum(); pt(ax[0],n,(d.P*w).sum(),np.sqrt((d.e**2*w**2).sum()),'#2a78d6','s')
pt(ax[0],lab[6],.178,.009,'#2a78d6','s')
for a,g in((ax[1],'same'),(ax[2],'other')): d=q[(q.src=='G4')&(q.g==g)&(q.cl=='hard')]; w=d.n/d.n.sum(); pt(a,lab[6],100*(d.share*w).sum(),100*np.sqrt((d.err**2*w**2).sum()),'#2a78d6','s')
for s,n in(('c_bar',lab[7]),('c_wall',lab[8]),('c_cham',lab[9]),('c_world',lab[10]),('f_world',lab[11])): pt(ax[0],n,t.P[s],t.eP[s],'#1baf7a','D'); pt(ax[1],n,100*t.same[s],100*t.esame[s],'#1baf7a','D'); pt(ax[2],n,100*t.other[s],100*t.eother[s],'#1baf7a','D')
for a,x,g in zip(ax,('share with a pulse in the wall','with the other bar of the arm [%]','with a bar of another arm [%]'),('P','same','other')):
    v,e=(m.P_miss['3He'],m.e['3He']) if g=='P' else (100*l.missing_share['3He',g],100*l.err['3He',g]); a.axvspan(v-e,v+e,color='.85',lw=0,zorder=0); a.set(xlabel=x,xlim=(0,None)); a.grid(axis='y',alpha=.15)
ax[0].set_yticks(list(y.values())); ax[0].set_yticklabels(list(y)); fg.tight_layout(); fg.savefig('fig_origin.png',dpi=150)
