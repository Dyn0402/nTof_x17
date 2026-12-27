"""yaw.py -- is the horizontal direction of a chamber (after the angle map) right in the common frame?  Beam-off muons through chamber R and a neighbour O.
The two strip points fix the horizontal slope without any angle: t_pos = L/W.  offset = median(measured tan - t_pos) in R's local x.
A turn of the frame of R, or a sideways shift of R (4 mrad per mm), gives the SAME sign seen towards both neighbours; errors of distance or scale give opposite signs.
turn = (offset towards O1 + offset towards O2)/2.   Expectation fixed before looking: 0 +- 4 mrad (sideways place known to ~1 mm)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1lib import *
PERP={'A':'DB','C':'DB','D':'AC'}; rng=np.random.default_rng(3)
def off(R,o,nm,t0=.12,t1=.5,h=.07):
    q=load(R+o,nm=nm); q=q[(q.a>0)&(abs(q.ry)<25)&(q.txt>t0)&(q.txt<t1)&(abs(q.xr)<175)&(abs(q.yr)<178)&(abs(q.yo)<178)]
    d=(q.a-q.txt).to_numpy(float); c=np.median(d[abs(d)<.12])
    for _ in range(20): c=np.median(d[abs(d-c)<h])
    v=d[abs(d-c)<h]; s=1.4826*np.median(abs(v-c)); sg=np.sign(G.U_HAT[R]@G.W_HAT[o])   # local tan = -a*sg
    # flat background (chance pairs) does not move a median in a symmetric window
    return -sg*c*1e3,1.253*s/np.sqrt(len(v))*1e3,len(v),s*1e3
rows=[]
for R in 'ACD':
    for nm in ('','_nomap'):
        for t1,h in ((.5,.07),(.4,.07),(.6,.07),(.5,.04),(.5,.1)):
            a=[off(R,o,nm,t1=t1,h=h) for o in PERP[R]]
            rows.append(dict(R=R,map='mapped' if nm=='' else 'unmapped',t1=t1,win=h,to1=a[0][0],e1=a[0][1],n1=a[0][2],to2=a[1][0],e2=a[1][1],n2=a[1][2],turn=(a[0][0]+a[1][0])/2,err=np.hypot(a[0][1],a[1][1])/2,scale=(a[0][0]-a[1][0])/2))
t=pd.DataFrame(rows).round(1); t.to_csv(D+'yaw.csv',index=False); print(t.to_string())
