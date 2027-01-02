from lib11 import *
PF=geo.PF
VAR=dict(page=dict(),wide05=dict(wid=1.05),wide10=dict(wid=1.1),wide15=dict(wid=1.15),wide20=dict(wid=1.2),narrow10=dict(wid=.9),oldaxes=dict(P=np.array([10.9,7.])+geo.FAST[2],turn=False),slowplace=dict(P=geo.PS),centred=dict(P=(0.,0.)),even=None)
for nm,(dx,dz) in dict(xm4=(-4,0),xp4=(4,0),zm4=(0,-4),zp4=(0,4),half=(-PF[0]/2,-PF[1]/2)).items(): VAR[nm]=dict(P=PF+np.array([dx,dz]))
def weight(q,v):
    """births weight for beam variant v (dict of geo.dens arguments, None = even)"""
    w=q.att.to_numpy(float)/q.pr.to_numpy(float)
    if v is not None: w=w*geo.dens(q.bx,q.bz,**v)/geo.NORM
    return w
def load(a): q=pd.read_parquet(ME+f'mod_{a}.parquet'); return q[clean(q.x,q.y,a)&q.E.between(3,9)].reset_index(drop=True)
def dat(a,**k): d=data(a,**k); d=d[clean(d.x,d.y,a)&d.E.between(3,9)].reset_index(drop=True); d['s']=(d.x-LC[a]*d.tx)/np.sqrt(1+d.tx**2); d['yt']=d.y-LC[a]*d.ty+35; return d
