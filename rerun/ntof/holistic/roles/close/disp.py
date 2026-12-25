"""disp.py SAMPLE [first n cols] -- waveform displays: each event x view (left) and y view (right), strip position against time; colour = ADC on a scale 0..max/2; red = stronger track, cyan = weaker track, drawn from its fitted start over the drift time of the gap; thick part = 5-95 % of the fitted charge"""
import sys,os; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from types import SimpleNamespace
from wft import io as wio; O='/media/ucla/work/ntof_pass2/holistic/close/'; F=dict(A=(3,4),C=(7,8)); V={'A':.0362,'C':.0362}; TP=140.
def posmaps():
    import glob; from ntof_tracking import wft_beam as WB; P={}
    for a in 'AC': c=WB.beam_config(a,'run_145','stat090_0000'); m=wio.strip_position_map(c); P[a]=[m[c.MX17_FEU_X],m[c.MX17_FEU_Y]]
    return P
def draw(ax,W,noise,pos,r,p,lim=None):
    o=np.argsort(np.where(np.isfinite(pos),pos,1e9)); o=o[np.isfinite(pos[o])]; ps=pos[o]; w=W[o]; c=[r[f'{p}_p01'],r[f'{p}_p02']]; lo,hi=min(c)-22,max(c)+22
    if lim: lo,hi=lim
    k=(ps>=lo)&(ps<=hi); m=max(np.percentile(w[k],99.5),150); ax.imshow(w[k].T,aspect='auto',origin='lower',extent=[ps[k][0]-.39,ps[k][-1]+.39,-30,W.shape[1]*60-30],vmin=0,vmax=.7*m,cmap='Greys',interpolation='nearest')
    d=noise[o][k]; bad=(d<=0.5)|(~np.isfinite(d)); 
    for z in ps[k][bad]: ax.axvspan(z-.39,z+.39,color='orange',alpha=.35,lw=0)
    for i,col in ((1,'r'),(2,'c')):
        t0=r[f'{p}_t0{i}']; ta=r[f'{p}_tan_theta{i}']; v=V[r.arm]; u=np.array([0,28/v]); ax.plot(r[f'{p}_p0{i}']+ta*v*u,t0+TP+u,color=col,lw=.7,ls='--'); u=np.array([r[f'{p}_beg{i}'],r[f'{p}_end{i}']])-t0; ax.plot(r[f'{p}_p0{i}']+ta*v*u,t0+TP+u,color=col,lw=1.6,alpha=.8)
    ax.set_xlim(lo,hi); ax.set_ylim(-30,W.shape[1]*60-30); ax.tick_params(labelsize=6)
if __name__=='__main__':
    nm=sys.argv[1]; Z=np.load(O+f'wf_{nm}.npz'); S=pd.read_parquet(O+f'sel_{nm}.parquet'); PM=posmaps(); lo=int(sys.argv[2]) if len(sys.argv)>2 else 0; n=int(sys.argv[3]) if len(sys.argv)>3 else len(S); S=S.iloc[lo:lo+n]; nc=4; nr=int(np.ceil(len(S)/nc)); f,ax=plt.subplots(nr,2*nc,figsize=(17,2.75*nr),squeeze=False)
    for i,(j,r) in enumerate(S.iterrows()):
        for k,p in enumerate('xy'): b=ax[i//nc,2*(i%nc)+k]; draw(b,Z['W'][j][k],Z['noise'][j][k],PM[r.arm][k],r,p); b.set_title(f"#{j} {r.arm}{p} "+(f"dt {r['dt']:.0f} s {r.s:.0f} dx {r.dx:.0f} dy {r.dy:.0f}" if k==0 else f"q {r.q_total1:.0f}/{r.q_total2:.0f} {'child ' if r.child else ''}{'resc' if r.resc else ''}"),fontsize=7)
    for b in ax.flat:
        if not b.has_data(): b.axis('off')
    f.tight_layout(pad=.4); f.savefig(O+f'disp_{nm}_{lo:02d}.png',dpi=80); print(nm,len(S))
