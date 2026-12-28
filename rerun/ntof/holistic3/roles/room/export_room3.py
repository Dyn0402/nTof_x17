"""export_room.py <day> <out.txt> -- parts_all.json (ear2_room) of one day -> table for Geant4 (RoomBuilder.cc).
Line: id|tag|matkey|rho[g/cm3]|kg|keepmass|shape|numbers|R (9, row-major, active)|t (3) [mm].  Shapes in the Geant4 local frame (axis z):
 box hx hy hz ; tube rin rout hz ; cone ri1 ro1 ri2 ro2 hz ; ext hz nh npts x y ... | per hole npts x y ...
Parts that MX17_Full_Geant builds itself are left out here (list DUP), all others are decided by overlap inside Geant4."""
import json,re,sys,math,collections
import numpy as np
from scipy.spatial.transform import Rotation as Ro
D='/media/ucla/work/ntof_pass2/holistic3/room/'; day,out=sys.argv[1:3]
P=[p for p in json.load(open(D+'model/'+__import__('os').environ.get('PARTS','parts_all.json')+'')) if (p.get('date_from') or '0')<=day<=(p.get('date_to') or '9')]
# one source per object: these come from MX17_Full_Geant (shared chamber module, capsule STEP, wall bars, plastic bars, LS vessel of the STEP file)
DUP=r'^(capsule_|mx17_(board|cage|cathode|flange|foam|gas_|gasframe|support|window)|arm_(ampgas|backfoil|mesh)|plastic\d_bar|arm_early_plastic\d_bar|wall_bars|b2_cell|ls_(edge|funnel|neck|pmt)|arm_ls_funnel)'
OUTSIDE=r'^(fluka_soil|fluka_isr|plan_)'     # behind 0.4-0.5 m of concrete
rep=collections.defaultdict(float); lines=[]; mass=collections.defaultdict(lambda:[0.,0.,0.,0])
Rz=Ro.from_euler('x',-90,degrees=True).as_matrix()     # local z -> +y ; local y -> -z
def tag(p):
    i,m,g=p['id'],p['material'],p['group']
    if m=='concrete': return 'concrete'
    if i.startswith('fluka_dump') or i.startswith('fluka_roof_bpe') or i=='fluka_pipe_wide': return 'dump'
    if i.startswith('fluka_'): return 'collimator'
    if i.startswith(('pile_lipe','pf_lipe')): return 'lipe'
    if g=='shielding_floor' or i.startswith(('pile_','pf_sheet','pf_grey')) and g!='beamline': return 'pile_pe' if m.startswith('PE') else 'pile_pb'
    if i=='pf_pb_stack': return 'stack'
    if g=='beamline': return 'pipe'
    if re.match(r'^(vs_cab|cab_(fall|colw|mains|rib|earth|rack_coil)|room_tray\d_cables|room_basket_cables|h3_sensor_cable|vs_gas_(in|out|BA|BC|DC)|arm_braid)',i): return 'cables'
    if i.startswith('bin_tray') or i.startswith('photo_spill'): return 'trays'
    if re.match(r'^(b\d_bottle|b\d_(elbow|fit|foil|riser|stub|tube)|arm_ls|ls_clamp)',i): return 'bottles'
    if m in('mixed','FR4') or 'pcb' in i: return 'electronics'
    if g=='detector' and re.match(r'^(plastic|vs_pmt|arm_plastic)',i): return 'pmts'
    if m in('PE','plastic','PLA','wood','mylar'): return 'plastics'
    if m=='Al' : return 'aluminium'
    if m in('Fe','SS','steel'): return 'iron'
    return 'other'
def fmt(v): return ' '.join(f'{x:.6g}' for x in v)
def add(i,p,shape,nums,R,t,kg,keep=0,rho=None):
    r=p['rho'] if rho is None else rho; m=p['material']
    if m=='mixed': m='cable' if tag(p)=='cables' else 'elec'
    if p.get('density')==0 or not r or r<1e-6: r=1e-6
    lines.append('|'.join([i,tag(p),m,f'{r:.6g}',f'{kg:.6g}',str(keep),shape,nums,fmt(np.asarray(R).ravel()),fmt(t)]))
def dp(pts,eps):
    pts=np.asarray(pts,float)
    if len(pts)<3: return pts
    a,b=pts[0],pts[-1]; d=b-a; L=np.linalg.norm(d)
    w=pts-a; dist=np.linalg.norm(w,axis=1) if L<1e-9 else np.linalg.norm(np.cross(w,d/L),axis=1); k=int(dist.argmax())
    return np.vstack([dp(pts[:k+1],eps)[:-1],dp(pts[k:],eps)]) if dist[k]>eps else np.array([a,b])
nseg=0
for p in P:
    k=p['kg'] or 0; mass[p['material']][0]+=k
    if re.match(DUP,p['id']): mass[p['material']][1]+=k; continue
    if re.match(OUTSIDE,p['id']) or p['material'] in('vacuum','air','He3'): mass[p['material']][2]+=k; continue
    mass[p['material']][3]+=1; s=p['shape']; R=Ro.from_euler('XYZ',p.get('rot') or [0,0,0],degrees=True).as_matrix(); t=p.get('pos',[0,0,0])
    if s=='box': add(p['id'],p,'box',fmt(np.array(p['size'])/2),R,t,k)
    elif s in('cyl','tube'): add(p['id'],p,'tube',fmt([p.get('r_in',0) if s=='tube' else 0,p.get('r_out',p.get('r')),p['h']/2]),R@Rz,t,k)
    elif s=='cone': add(p['id'],p,'cone',fmt([p.get('r1_in',0),p['r1'],p.get('r2_in',0),p['r2'],p['h']/2]),R@Rz,t,k)
    elif s=='prism':
        def ring(q):
            q=[(x,-z) for x,z in q]; o=[q[0]]
            for a in q[1:]:
                if math.dist(a,o[-1])>.02: o.append(a)
            if math.dist(o[0],o[-1])<.02: o.pop()
            return f'{len(o)} '+fmt(np.array(o).ravel())
        c=np.array(t,float)+R@np.array([0,p['h']/2,0]); H=p.get('holes',[])
        add(p['id'],p,'ext',f"{p['h']/2:.6g} {len(H)} "+' '.join([ring(p['poly']),*[ring(h) for h in H]]),R@Rz,c,k)
    elif s=='path':
        q=dp(p['pts'],max(4.,.5*p['r'])); r=p['r']; q=[np.array(x) for x in q]; o=[q[0]]          # drop vertices closer than 2 r
        for a in q[1:-1]:
            if np.linalg.norm(a-o[-1])>2.2*r: o.append(a)
        if len(o)>1 and np.linalg.norm(q[-1]-o[-1])<2.2*r: o.pop()
        o.append(q[-1]); seg=[]
        for j in range(len(o)-1):
            u=o[j+1]-o[j]; L=np.linalg.norm(u)
            if L<1e-6: continue
            seg.append([o[j],u/L,L])
        cut=[[.05,.05] for _ in seg]
        for j in range(len(seg)-1):
            c=np.clip(seg[j][1]@seg[j+1][1],-1,1); x=min(r*math.tan(math.acos(c)/2),3*r)+.05; cut[j][1]=x; cut[j+1][0]=x
        S=[(a+u*c0,u,L-c0-c1) for (a,u,L),(c0,c1) in zip(seg,cut) if L-c0-c1>.5]
        if not S: a=np.array(p['pts'][0]); print('path lost',p['id'],k); continue
        Ls=sum(x[2] for x in S); rho=k*1e6/(math.pi*r*r*Ls)   # g/cm3: the mass of the path on the shortened segments
        for j,(a,u,L) in enumerate(S):
            z=u; x=np.cross(z,[0,1,0] if abs(z[1])<.9 else [1,0,0]); x/=np.linalg.norm(x); y=np.cross(z,x)
            add(f"{p['id']}#{j}",p,'tube',fmt([0,r,L/2]),np.stack([x,y,z],1),a+u*L/2,k*L/Ls,1,rho); nseg+=1
# vacuum inside the beam line (cut by whatever stands in it)
I=np.eye(3)
def vac(n,y0,y1,r0,r1=None):
    r1=r1 or r0; lines.append('|'.join([n,'vacuum','vacuum','1e-20','0','0','cone',fmt([0,r0,0,r1,(y1-y0)/2]),fmt((I@Rz).ravel()),fmt([0,(y0+y1)/2,0])]))
for j,(a,b,r0,r1) in enumerate([(-4727.3,-3727.3,34.545,26.364),(-3727.3,-2727.3,26.364,18.182),(-2727.3,-2227.3,18.182,14.091),(-2227.3,-1727.3,14.091,10.),(-1727.3,-1677.3,10.,10.517),(-1677.3,-1607.3,10.517,11.241),
    (-1607.3,-1250,50,50),(-1250,-901,100.5,100.5),(-901,-872,105,105),(-872,-577,106.5,106.5),(-577,-546,82,82),(-546,-523.05,33,33),(1093.05,1117,95,95),(1117,2005,93.5,93.5),(2005,2018,99.5,99.5),(2018,2307.5,99.5,99.5),(2307.5,2332.5,100,100),(2332.5,3990,158.5,158.5),(3990,4900,75,75)]): vac(f'VAC_{j}',a,b,r0-.02,r1-.02)
open(out,'w').write('\n'.join(lines)+'\n'); print(len(P),'parts',len(lines),'lines',nseg,'cable segments')
json.dump({k:v for k,v in mass.items()},open(out+'.mass.json','w')); print({k:[round(x,2) for x in v] for k,v in mass.items()})
tg=collections.Counter()
for l in lines: f=l.split('|'); tg[f[1],f[2]]+=float(f[4])
for k,v in sorted(tg.items()): print(k,round(v,2))
