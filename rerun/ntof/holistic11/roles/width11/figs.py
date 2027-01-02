"""figs.py -- the three figures"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','legend.frameon':False,'legend.fontsize':9,'axes.grid':True,'grid.color':'#eee','axes.axisbelow':True})
B,O,G,K='#2a78d6','#eb6834','#1baf7a','#333'; AC=dict(A=B,C=O,D=G); MK=dict(A='o',C='s',D='^'); import sys; OUT=sys.argv[1]
H=pd.read_csv('by_height.csv'); E=pd.read_csv('by_energy.csv'); h=H[H.arm=='all']; e=E[E.arm=='all']; X=pd.read_csv('cols_robust.csv')
f,ax=plt.subplots(1,2,figsize=(8.6,3.7),sharey=True); ym=[-25,10,31.5,49]; a=ax[0]
a.errorbar(ym,h.V,h.e,xerr=[20,15,6.5,11],fmt='o',color=K,ms=6,label='data, A + C + D')
for c,co,l,m in(('wide10',B,'beam 10 % wider','-'),('wide20',B,'beam 20 % wider','--'),('half',O,'fast beam half way to the capsule axis','-')): a.plot(ym,h[c],m,color=co,lw=2,label=l)
a.set(xlabel='height on the capsule from its centre [mm]',ylabel='missing variance V [mm²]',ylim=(-3,46)); a.annotate('neck',(49,28.5),ha='center',color='#555'); a.legend(loc='upper left')
a=ax[1]; a.errorbar(e.Ed,e.V,e.e,fmt='o',color=K,ms=6,label='data, A + C + D'); hh=pd.read_csv('h3.csv').query("est=='mean' and cells=='all'").set_index('cause').a
a.plot(e.Ed,hh['S']*e.S,'-',color=O,lw=2,label='16 % more scattering variance'); a.plot(e.Ed,0*e.Ed+hh['const'],'-',color=G,lw=2,label='constant angle error'); a.plot(e.Ed,e.wide10,'-',color=B,lw=2,label='beam 10 % wider'); a.set(xlabel='plastic energy [MeV]'); a.legend(loc='upper right'); f.tight_layout(); f.savefig(OUT+'/fig_height_energy.png',dpi=150)
f,ax=plt.subplots(1,3,figsize=(9,3.3),sharey=True)
for a,c in zip(ax,'ACD'):
    g=X[X.arm==c]; a.axhline(0,color='#aaa',lw=1); a.errorbar((g.lo2+g.hi2)/2,g.V,g.E,xerr=(g.hi2-g.lo2)/2,fmt='o',color=B,ms=6); a.set(title=f'chamber {c}',xlabel='x in the chamber [mm]',xlim=(-100,100),ylim=(-38,100))
    if c!='A': a.axvspan(*(dict(C=(0,50),D=(-5,60))[c]),color='#f0f0f0'); a.text(dict(C=25,D=30)[c],-33,'not used',ha='center',fontsize=9,color='#777')
ax[0].set_ylabel('missing variance V [mm²]'); f.tight_layout(); f.savefig(OUT+'/fig_columns.png',dpi=150)
f,a=plt.subplots(figsize=(7,3.8)); R=pd.read_csv('a4_cells.csv').query("by=='all'").set_index('arm')
n=['extra width\nin the data','beam 10 %\nwider','beam 20 %\nwider','fast beam at the\nplace of the slow']; w=.26
for i,c in enumerate('ACD'):
    r=R.loc[c]; v=[(r.new+r.old)/2,r.d_wide10,r.d_wide20,r.d_slowplace]; er=[max(r.e_new,r.e_old),0,0,0]; x=np.arange(4)+(i-1)*w; a.bar(x,v,w-.03,color=AC[c],label=f'chamber {c}'); a.errorbar(x[:1],v[:1],er[:1],fmt='none',color=K)
a.set_xticks(range(4),n); a.set_ylabel('variance of the miss distance [mm²]'); a.grid(axis='x',visible=False); a.legend(); f.tight_layout(); f.savefig(OUT+'/fig_beam.png',dpi=150)
