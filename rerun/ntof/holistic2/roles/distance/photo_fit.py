"""T3: distance between opposite chambers from photos taken from above. The tops of the four Al gas frames (440 x 30 mm, CAD) lie in one horizontal plane.
Unknown: homography plane->pixels (8) and the place and angle of the four frames; the scale comes from the 440 x 30 mm rectangles only, not from the survey.
Result: distance of the inner frame faces minus 2 x 5 mm flange = distance of the window faces."""
import numpy as np
from scipy.optimize import least_squares
def t(p,o,sc,off): return [o[0]+(p[0]-off[0])*sc,o[1]+(p[1]-off[1])*sc]
P={}
# corners: chamber -> [outer/first end, inner/first, inner/last, outer/last]; order made consistent below: (end,face)
s=1.0352/4.5; O={'TL':((620,360),(0,0)),'TR':((1310,360),(966,0)),'BR':((1310,1020),(966,966)),'BL':((620,1020),(0,966))}
f=lambda k,x,y:t((x,y),O[k][0],s,O[k][1])
P['2 July']=dict(px=1.47,B=[f('TL',256,262),f('TL',449,262),f('BL',468,1203),f('BL',272,1201)],C=[None,f('TL',492,443),f('TR',1290,457),f('TR',1290,268)],D=[f('TR',1288,498),f('TR',1100,498),f('BR',1086,1385),f('BR',1270,1385)],A=[f('BL',286,1442),f('BL',284,1248),f('BR',1042,1226),f('BR',1045,1415)])
s2=480/950; O2={'TL':((404,1072),(0,0)),'TR':((1644,1169),(960,0)),'BR':((1595,2482),(960,960)),'BL':((234,2433),(0,960))}
g=lambda k,x,y:t((x,y),O2[k][0],s2,O2[k][1])
P['10 July']=dict(D=[g('TL',521,585),g('TL',683,600),g('BL',868,1140),g('BL',698,1136)],A=[None,g('TL',712,738),g('TR',1318,790),g('TR',1322,655)],B=[g('TR',1325,828),g('TR',1192,813),g('BR',1220,1190),g('BR',1352,1195)],C=[g('BL',688,1330),g('BL',692,1175),g('BR',1195,1068),g('BR',1190,1210)])
O3={'TL':((290,40),(0,0)),'TR':((1000,40),(960,0)),'BR':((1050,850),(960,960)),'BL':((130,850),(0,960))}
h=lambda k,x,y:t((x,y),O3[k][0],.2,O3[k][1])
P['10 Aug']=dict(B=[h('TL',185,300),h('TL',470,305),h('BL',570,1265),h('BL',222,1262)],C=[None,h('TL',500,515),h('TR',1650,688),None],D=[h('TR',1668,738),h('TR',1418,728),h('BR',1410,1672),h('BR',1728,1676)],A=[h('BL',152,1695),h('BL',218,1328),h('BR',1335,1385),h('BR',1352,1735)])
pairs={'2 July':('B','D','C','A'),'10 July':('D','B','A','C'),'10 Aug':('B','D','C','A')}   # left,right,top,bottom
rect=np.array([[-220,30.],[-220,0],[220,0],[220,30]])      # along, outward from inner face
def world(p,side):                                         # side: L,R,T,B ; p=(cx,cy,phi)
    a=rect[:,0]; w=rect[:,1]
    base={'L':np.c_[-w,a],'R':np.c_[w,a],'T':np.c_[a,-w],'B':np.c_[a,w]}[side]
    c,s=np.cos(p[2]),np.sin(p[2]); return base@np.array([[c,s],[-s,c]])+p[:2]
def run(q,names,rng=None,jit=0):
    sides='LRTB'; ob=[];ix=[]
    for i,n in enumerate(names):
        for j,c in enumerate(q[n]):
            if c is not None: ob.append(c); ix.append((i,j))
    ob=np.array(ob,float); 
    if rng is not None: ob=ob+rng.normal(0,jit,ob.shape)
    cen=ob.mean(0); sc=np.ptp(ob[:,0])/480.
    def W(v):
        X=[world(np.r_[v[8:11]],'L')]; X=[None]*4
        X[3]=world(np.array([0,210.,0]),'B'); X[0]=world(np.array([-209+v[8],v[9],v[10]/100]),'L'); X[1]=world(np.array([209+v[11],v[12],v[13]/100]),'R'); X[2]=world(np.array([v[14],-210+v[15],v[16]/100]),'T'); return X
    def res(v):
        X=W(v); Z=np.array([X[i][j] for i,j in ix]); d=1+(v[6]*Z[:,0]+v[7]*Z[:,1])/1e4
        u=(v[0]*Z[:,0]+v[1]*Z[:,1])*sc/d+v[2]+cen[0]; w=(v[3]*Z[:,0]+v[4]*Z[:,1])*sc/d+v[5]+cen[1]; return np.r_[u-ob[:,0],w-ob[:,1]]
    r=least_squares(res,np.r_[1,0,0,0,1,0,0,0,np.zeros(9)],x_scale=np.r_[.1,.1,5,.1,.1,5,1,1,np.ones(9)*3]); X=W(r.x)
    mid=lambda a:(a[1]+a[2])/2
    lr=[X[1][k][0]-X[0][k][0] for k in (1,2)]; tb=[X[3][k][1]-X[2][k][1] for k in (1,2)]
    cx=[X[i][:,0].mean() for i in range(4)]; cy=[X[i][:,1].mean() for i in range(4)]; fl=[(X[i][1]+X[i][2])/2 for i in range(4)]; mx=(fl[0][0]+fl[1][0])/2; my=(fl[2][1]+fl[3][1])/2
    return np.array([np.mean(lr)-10,np.mean(tb)-10,lr[1]-lr[0],tb[1]-tb[0],fl[0][1]-my,fl[1][1]-my,fl[2][0]-mx,fl[3][0]-mx]),np.sqrt(np.sum(r.fun**2)/(len(r.fun)-17)),sc
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for k,q in P.items():
        v,rms,sc=run(q,pairs[k]); js=max(rms,1.); b=np.array([run(q,pairs[k],rng,js)[0] for _ in range(60)]).std(0)
        n=pairs[k]; print(f'{k}: windows {n[0]}-{n[1]} {v[0]:.1f}+-{b[0]:.1f} mm, {n[2]}-{n[3]} {v[1]:.1f}+-{b[1]:.1f} mm; wedge {v[2]:.1f}+-{b[2]:.1f}, {v[3]:.1f}+-{b[3]:.1f}; click rms {rms:.2f} px ({sc:.2f} px/mm)')
        sg=1 if n[0]=='B' else -1      # image right = +x, down = +z on 2 July and 10 Aug, both reversed on 10 July
        print('    sideways place in the box [mm]: '+', '.join(f'{c} {a}={sg*v[4+i]:+.1f}+-{b[4+i]:.1f}' for i,(c,a) in enumerate(zip(n,'zzxx')))+'   (config: A x=-16.35, B z=-15.75, C x=+17.30, D z=+15.50)')
