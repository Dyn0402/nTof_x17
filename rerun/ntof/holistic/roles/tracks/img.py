import numpy as np,pandas as pd,matplotlib.pyplot as plt,simlib as S
from matplotlib.colors import LogNorm
f,ax=plt.subplots(3,4,figsize=(17,12)); 
for i,a in enumerate('ACD'):
    c=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['x_local','y_local','tanx','tany','ms','cosmic','wall_'+a],filters=[('gated','==',True),('run','>=',84)])
    L=c[(c.ms>=25)&~c.cosmic]; C=c[c.cosmic]
    for j,(d,p,t) in enumerate(((L,'x','beam >= 25 ms'),(L,'y','beam >= 25 ms'),(C,'x','beam off'),(C,'y','beam off'))):
        h=ax[i,j].hist2d(d[p+'_local'],d['tan'+p],bins=[np.arange(-200,201,5),np.arange(-.5,.501,.0125)],norm=LogNorm(),cmap='viridis'); f.colorbar(h[3],ax=ax[i,j]); ax[i,j].set_title(f'{a} {t}: tan{p} vs {p}',fontsize=9)
f.tight_layout(); f.savefig('fig_xtan.png',dpi=65)
