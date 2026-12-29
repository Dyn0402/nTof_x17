"""slope.py -- births against height (exp slope, top/bottom fifth) and across x (half width), from entry tracks at the plastic (|z| = 420 mm), lines at 20-200 and 60-200 mm; and only-plastic entry (entry plastic fired)."""
from pred import *; D=pd.read_parquet(CR+'cache/dat.parquet'); off=pd.read_parquet(H4+'cache/pairs_off.parquet'); off=off[off.pair=='AC']
def at(z,i,Z=420.): t=(Z-z['p0_z'+i].abs())/z['d_z'+i].abs(); return (z['p0_y'+i]+t*z['d_y'+i]).to_numpy(),(z['p0_x'+i]+t*z['d_x'+i]).to_numpy()
S,w=load('flat'); r=np.random.default_rng(4); t={}
for i in '12': t[i]=smear(S[[f'p{c}{i}' for c in 'xy']].to_numpy(float)/S[[f'pz{i}']].to_numpy(float),S['arm'+i].to_numpy(),r)
g=geom(*sum(([S[[f'g{c}{i}' for c in 'xyz']].to_numpy(float),t[i]] for i in '12'),[])); e1=S.inward1.to_numpy(); Zs=lambda i:np.sign(S['gz'+i].to_numpy())*420-S['gz'+i].to_numpy(); X={i:(S['gy'+i].to_numpy()+Zs(i)*t[i][:,1],S['gx'+i].to_numpy()+Zs(i)*t[i][:,0]) for i in '12'}; sy=np.where(e1,X['1'][0],X['2'][0]); sx=np.where(e1,X['1'][1],X['2'][1])
E=np.linspace(-200,200,11); cut=lambda z,lo:(z.doca<20)&(z.vy.abs()<45)&(z.open>129.1); 
for lo in (20,60):
    sm=(cut(g,lo)&(g.r>=lo)&(g.r<200)).to_numpy(); c=off[cut(off,lo)&off.vax.between(lo,200)]; ca,cb=at(c,'1'),at(c,'2'); hi=ca[0]>cb[0]; cy,cx=np.where(hi,ca[0],cb[0]),np.where(hi,ca[1],cb[1])
    for lab,sl in (('late',(2,)),('early',(0,1))):
        d=D[D.inn&D.w.isin(sl)&cut(D,lo)&(D.vax>=lo)]; a,b=at(d,'1'),at(d,'2'); k=d.trig_in.to_numpy(); dy,dx=np.where(k,a[0],b[0]),np.where(k,a[1],b[1]); f=sum(LIVE[s] for s in sl)/BOFF
        for nm,q,cq,sq in (('height',dy,cy,sy),('across',dx,cx,sx)):
            n=np.histogram(q,E)[0]; h=np.histogram(cq,E)[0]; y=n-f*h; v=n+f*f*h; out=[]
            by=S.by.to_numpy() if nm=='height' else S.bx.to_numpy(); wt=w*(1 if lab=='late' else (1-frac())+frac()*spec(S['T'].to_numpy())*w[sm].sum()/(w*spec(S['T'].to_numpy()))[sm].sum())
            for s in np.arange(-2.4,2.41,.1):
                u=wt*(np.exp(s*by/240) if nm=='height' else np.exp(s*((by/150)**2-.6))); m=np.histogram(sq[sm],E,weights=u[sm])[0]; mv=np.histogram(sq[sm],E,weights=u[sm]**2)[0]; k_=y.sum()/m.sum(); out.append((((y-k_*m)**2/(v+k_*k_*mv+(.05*k_*m)**2)).sum(),s))
            o=np.array(out); i=o[:,0].argmin(); ok=o[o[:,0]<o[i,0]+max(1,o[i,0]/8),1]; print(lo,lab,nm,'chi2 min %.1f / 8 at slope %.1f (%.1f..%.1f)  at 0: %.1f'%(o[i,0],o[i,1],ok.min(),ok.max(),o[abs(o[:,1]).argmin(),0]),'as used (top/bottom 3.4 = 1.22): %.1f'%o[abs(o[:,1]-1.2).argmin(),0] if nm=='height' else '')
