"""figs.py -- fig_pairs.png (angle per pair of arms, data and components), fig_tail.png (side band), fig_accept.png (X17 and internal pairs) """
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from lib import PAIRS,OPP
plt.rcParams.update({'font.size':10.5,'axes.edgecolor':'#666','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','axes.spines.top':False,'axes.spines.right':False})
C=[('displaced','unrelated tracks','#b9b9b9'),('cosmic','cosmic muons','#8d99ae'),('crossing','one electron crossing','#7fb3d5'),('b12','two electrons of one $^{12}$B decay','#e9b872'),('al','two electrons of one Al capture','#a3c9a8'),('alpair','internal pair of the Al line','#c98bb9')]
R=pd.read_csv('model3.csv'); S=pd.read_csv('model3_sum.csv').set_index('sample')
def pan(ax,q,t):
    g=q.groupby('lo')[['data','exp']+[c[0] for c in C]].sum(); w=10; b=np.zeros(len(g)); x=g.index.to_numpy()+5
    for c,l,k in C: ax.bar(x,g[c],w,bottom=b,color=k,label=l,lw=0); b+=g[c].to_numpy()
    n=g.data.to_numpy(); ax.errorbar(x,n,np.sqrt(np.maximum(n,1)),fmt='o',ms=4,color='#222',capsize=0,label='data'); ax.set_title(t,fontsize=10.5,loc='left'); ax.set_xlabel('opening angle [deg]')
if __name__=='__main__':
    f,a=plt.subplots(2,3,figsize=(11.5,7)); 
    for x,p in zip(a.flat,['AC','AB','BC','AD','CD','BD']): q=R[R.pair==p]; pan(x,q,f'{p[0]} and {p[1]}: {q.data.sum()} seen, {q.exp.sum():.1f} expected'+(' (26-76 ms)' if 'D' in p else ' (8-76 ms)'))
    a[0,0].set_ylabel('pairs per 10 deg'); a[1,0].set_ylabel('pairs per 10 deg'); h,l=a[0,0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=9.5); f.tight_layout(rect=(0,.08,1,1)); f.savefig('fig_pairs.png',dpi=150); plt.close(f)
    f,a=plt.subplots(1,3,figsize=(11.5,4)); 
    for x,w in zip(a,['8-12','12-26','26-76']): q=R[(R.pair=='AC')&(R.win==w)]; pan(x,q,f'A and C, {w} ms: {q.data.sum()} seen, {q.exp.sum():.1f} expected'); x.axvspan(110,150,color='#eee',zorder=0)
    a[0].set_ylabel('pairs per 10 deg'); h,l=a[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,frameon=False,fontsize=9.5); f.tight_layout(rect=(0,.14,1,1)); f.savefig('fig_ac.png',dpi=150)
