"""fig_gap.py -- pixe/gap.csv, around.csv -> fig_pixe_gap.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=pd.read_csv('pixe/gap.csv').set_index('pixe'); d=pd.read_csv('pixe/around.csv'); f,a=plt.subplots(1,2,figsize=(10.5,5),width_ratios=[1,2.6]); C=dict(off='.5',k='C0',full='C1'); N=dict(off='no PIXE',k='--pixe k',full='--pixe full')
for i,m in enumerate(C): a[0].errorbar(i,g['all'][m],g['all err'][m],fmt='o',color=C[m],capsize=3)
a[0].set_xticks(range(3),['no PIXE','--pixe k','--pixe full']); a[0].set_xlim(-.5,2.5); a[0].set_ylim(0,800); a[0].set_ylabel('X-ray conversions per 10$^5$ tracked electrons')
B=np.arange(1.5,10.6,.3)
for m,o in(('k',-.03),('full',.03)): v=d.near[d['mode']==m]; h=np.histogram(v,B)[0]; a[1].errorbar((B[1:]+B[:-1])/2+o,100*h/len(v),100*h**.5/len(v),fmt='o',ms=4,color=C[m],label=N[m])
a[1].set_ylim(0); y=a[1].get_ylim()[1]
for e,n in((2.96,'Ar'),(5.41,'Cr'),(6.40,'Fe'),(7.47,'Ni'),(8.04,'Cu')): a[1].axvline(e,color='k',lw=.5,ls=':'); a[1].text(e+.05,y*.97,n+' K',fontsize=9,va='top')
a[1].set_xlabel('energy within 1.5 mm of the conversion point [keV]'); a[1].set_ylabel('share of the conversions per 0.3 keV [%]'); a[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.45,.88)); f.tight_layout(); f.savefig('fig_pixe_gap.png',dpi=130)
