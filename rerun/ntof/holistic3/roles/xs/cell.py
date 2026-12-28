from PIL import Image; import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
a=Image.open('am/p-000.png').convert('RGB'); print(a.size); g=np.asarray(a).astype(float).mean(2)
if g.shape[0]>g.shape[1]: g=g.T
fig,ax=plt.subplots(2,1,figsize=(16,14)); ax[0].imshow(a.resize((a.size[0]*3,a.size[1]*3),3),extent=(0,a.size[0],a.size[1],0)); ax[0].set_xticks(range(0,a.size[0],20)); ax[0].set_yticks(range(0,a.size[1],20)); ax[0].grid(alpha=.3); ax[0].tick_params(labelsize=7)
W=[]
for x in range(0,g.shape[1],4):
    c=g[:,max(0,x-1):x+2].mean(1); bg=np.percentile(c,85); d=c<bg*.62; i=np.where(d)[0]; W.append((x,len(i),i.min() if len(i) else 0,i.max() if len(i) else 0))
W=np.array(W); ax[1].plot(W[:,0],W[:,1],'.-'); ax[1].plot(W[:,0],W[:,3]-W[:,2]+1,'.-',alpha=.5); ax[1].grid(); fig.tight_layout(); fig.savefig('cell.png',dpi=80); print(W[::4].tolist())
