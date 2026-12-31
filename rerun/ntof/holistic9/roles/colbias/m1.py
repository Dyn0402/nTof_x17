"""m1.py -- do muons share the bias of the electrons? muon residual (reco - line of the two chambers) against the predicted bias -d/L, beam-off and in-beam muons; the same for held-out electrons (odd blocks) as control"""
from cm import *
import json
M=json.load(open('maps.json')); 
def look(m,x,y): ex,ey=np.array(m['ex']),np.array(m['ey']); return np.array(m['d_mm'])[np.clip(np.digitize(x,ex)-1,0,len(ex)-2),np.clip(np.digitize(y,ey)-1,0,len(ey)-2)]
p=pd.read_parquet('mup.parquet'); b=pd.read_parquet(H8+'refpoint/ib.parquet')
import sys; sys.path.insert(0,H8+'refpoint'); import lib; q=lib.pairs(b); q['ms']=q.t_since_flash_nsA/1e6
q=q[(q.ms>8)&((q.x0+14.8).abs()>50)&(q[['plastic_mv_this_armA','plastic_mv_this_armC']].min(axis=1)>0)]; print('in-beam candidate muons',len(q))
def reg(x,y):
    k=np.isfinite(x)&np.isfinite(y); x,y=x[k]-np.median(x[k]),y[k]-np.median(y[k]); w=np.ones(len(x))
    for _ in range(30): s=(w*x*y).sum()/(w*x*x).sum(); r=y-s*x; w=1/np.maximum(abs(r),2.)
    e=1.25*r68(r)/np.sqrt((x*x).sum()); return s,e,len(x),x.std()
for n,P in(('beam off',p),('in beam',q)):
    for a,o in(('A','C'),('C','A')):
        z=P[(P['rx'+o].abs()<60)&(P['ry'+o].abs()<60)&(P['ry'+a].abs()<60)&(P['rx'+a].abs()<80)]; x,y=z['x_local'+a].to_numpy(),z['y_local'+a].to_numpy(); pr=-1e3*look(M[a],x,y)/M[a]['lever']; r=z['rx'+a].to_numpy(); lx=(z.xmA-z.xmC).to_numpy()/450.2
        hole=(x>8)&(x<54) if a=='C' else np.zeros(len(x),bool); ins=(abs(x)<140)&(abs(y)<125)
        for nm,k in(('outside hole',ins&~hole),('hole',ins&hole),('hole, |tan|<.12',ins&hole&(abs(lx)<.12)),('outside, clean area',ins&~hole&(abs(x)<95)&(y>-125)&(y<60))):
            if k.sum()<30: continue
            s=reg(pr[k],r[k]); print(f'{n:9s} {a} {nm:20s} slope %.2f +- %.2f (n %d, rms of prediction %.1f mrad)'%s,'width before/after %.2f %.2f'%(r68(r[k]),r68(r[k]-pr[k])))
