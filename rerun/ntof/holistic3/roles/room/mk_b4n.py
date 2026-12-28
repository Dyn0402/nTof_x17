"""mk_var2.py -> model/r3_b4h.txt: B4C with the holder measured by role holder (plate 0.95 mm, Al arm), disc 22 mm off the pipe axis at y -35 (fastdata), no 3He line. model/r3_cov.txt: 3He capsule + 0.25 mm polyethylene film on the barrel (upper bound of the smooth cover seen by ref3)."""
import json,numpy as np
L=open('model/r3_0801_ins.txt').read().split('\n'); h=json.load(open('../holder/holder.json')); Rz='1 0 0 0 0 1 0 -1 0'; dx=1.1
area=lambda p:abs(sum(p[i][0]*p[i-1][1]-p[i-1][0]*p[i][1] for i in range(len(p))))/2
def ext(i,m,rho,hz,o,holes,y):
    A=area(o)-sum(area(q) for q in holes); kg=A*2*hz*1e-3*rho*1e-3; f=lambda p:' '.join(f'{x:.4g} {-z:.4g}' for x,z in p)
    print(i,round(kg*1e3,2),'g'); return f'{i}|b4cframe|{m}|{rho}|{kg:.5g}|0|ext|{hz} {len(holes)} {len(o)} {f(o)}'+''.join(f' {len(q)} {f(q)}' for q in holes)+f'|{Rz}|0 {y} 0'
sh=lambda p:[(x+dx,z) for x,z in p]; c=h['plate']['opening_centre_xz']; a=np.linspace(0,2*np.pi,37)[:-1]; hole=[(c[0]+32.5*np.cos(t),c[1]+32.5*np.sin(t)) for t in a]
b=[l for l in L if l and not l.startswith(('h3_','wall_al_6_A','wall_al_6_B','wall_al_6_C','wall_al_7_D'))]; yd=-28.; yp=yd-1.25-.5-.475
b+=[ext('b4h_plate','carbon_fibre',1.55,.475,sh(h['plate']['outline_xz']),[sh(hole)],yp),ext('b4h_arm','Al',2.7,3.25,sh(h['arm']['outline_xz']),[],yp-.475-.2-3.25)]
print('3He line removed:',len([l for l in L if l.startswith('h3_')]),'lines'); open('model/r3_b4n.txt','w').write('\n'.join(b)+'\n')
u=np.array([-.082,1,.097]); u/=np.linalg.norm(u); x=np.cross(u,[0,0,1.]); x/=np.linalg.norm(x); y=np.cross(u,x); R=np.stack([x,y,u],1); p=np.array([-12.2,-35,-5.7])+u*1.
kg=np.pi*(13.0**2-12.75**2)*42*1e-3*.95e-3; print('film g',kg*1e3); open('/dev/null','w').write('\n'.join([l for l in L if l]+[f"he_cover|cover|PE|0.95|{kg:.5g}|0|tube|12.75 13.0 21|{' '.join(f'{v:.7g}' for v in R.ravel())}|{' '.join(f'{v:.6g}' for v in p)}"])+'\n')
