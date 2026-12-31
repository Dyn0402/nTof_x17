"""mkmodel.py -- room tables of round 10 from room_model_v4 (roomcheck's corrected room r3, corrected beam pipe):
 1) no rear aluminium sheet (wall_al_6_A/B/C, wall_al_7_D), 2) the beam line stands on the measured beam axis (-6.90, -3.81) mm instead of (0, 0), 3) holder of the B4C disc moved with the disc: (-23, 1.3) -> (-28.6, -3.8). NOT PUBLIC."""
AX=(-6.90,-3.81); D=(-28.6+23,-3.8-1.3); SHEET=('wall_al_6_A','wall_al_6_B','wall_al_6_C','wall_al_7_D')
for i,o in(('r3_0709_ins','r10_none'),('r3_0801_ins','r10_3he'),('r3_b4n','r10_b4c')):
    L=[];n=[0,0,0]; ids=[]
    for l in open(f'../../room_model_v4/{i}.txt').read().splitlines():
        if not l: continue
        c=l.split('|')
        if c[0].startswith(SHEET): n[0]+=1; continue
        s=None
        if c[1] in('pipe','stack','vacuum','collimator') and not c[0].startswith(('pile_','room_')): s=AX; n[1]+=1; ids.append(c[0])
        if c[1]=='b4cframe': s=D; n[2]+=1
        if s: x,y,z=map(float,c[9].split()); c[9]=f'{x+s[0]:.6g} {y:.6g} {z+s[1]:.6g}'
        L.append('|'.join(c))
    open(f'model/{o}.txt','w').write('\n'.join(L)+'\n'); print(o,len(L),'parts; sheets removed, beam line moved, holder moved',n)
print(sorted({x.split('#')[0] for x in ids}))
