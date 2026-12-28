from meas import *
import runpy,rsolve
n='0515_081914503'; g=runpy.run_path(f'clicks/{n}.py'); w=photo.small(n).size
def cyl(C,uv,r):
    d=C.ray(*uv); a=d[0]**2+d[2]**2; b=2*(C.c[0]*d[0]+C.c[2]*d[2]); c=C.c[0]**2+C.c[2]**2-r*r; D=b*b-4*a*c
    return np.round(C.c+(-b-np.sqrt(max(D,0)))/2/a*d)
col=[l for l in g['lns'] if 'NE' in l[8]]; A=[p for p in g['pts'] if p[5]!='base'] 
S=dict(all=(g['pts'],g['lns']),chamber_col=(A,col),chamber_base=(g['pts'],[]),chamber_wall=(A,g['lns'][8:]))
for k,(p,l) in S.items():
    q=rsolve.run(n,p,l,g['c0'],g['look'],verb=0,**g['kw']); C=photo.Cam(q,w)
    print('==',k,'top rim front (1070,1066)',cyl(C,(1070,1068),157.5),'low front (1080,1117)',cyl(C,(1080,1117),157.5),'low right (1112,1103)',cyl(C,(1112,1103),157.5),'disc front',np.round(hit(C,(845,1310),'y',-1445)))
