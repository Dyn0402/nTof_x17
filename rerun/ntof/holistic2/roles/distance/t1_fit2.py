import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1lib import *
fm=lambda f:{k:round(float(v),3) for k,v in f.items()}
print('A-C lines: ratio scale  ty*dx/(tx*dy)-1 with map / without, by xr')
for nm in ['','_nomap']:
  for ro in ['AC','CA']:
    r,o=ro; d=pd.read_parquet(D+f'cache/pair_{ro}.parquet'); d=d[d.x_quality_ok&d.y_quality_ok&d.y_quality_ok_o&d.x_quality_ok_o]
    ur=G.U_HAT[r]; P=d[['p0_x','p0_y','p0_z']].to_numpy(float); Q=d[['p0_x_o','p0_y_o','p0_z_o']].to_numpy(float)
    S=G.STRIP_DIST['A']+G.STRIP_DIST['C']; X=(P-Q)@ur/S; Yt=(P-Q)[:,1]/S; tx=d['tanx'+nm].to_numpy(float); ty=d['tany'+nm].to_numpy(float)
    ok=(abs(tx-X)<.12)&(abs(ty-Yt)<.12)&(abs(X)<.5)&(abs(Yt)<.5)
    e=pd.DataFrame(dict(x=d.x_local.values,y=P[:,1],X=X,Y=Yt,ex=tx-X,ey=ty-Yt))[ok]; e.to_parquet(D+f'cache/ac_{r}{nm}.parquet')
    out=[]
    for lo,hi in [(-200,-150),(-150,-100),(-100,0),(0,100),(100,150),(150,200)]:
        q=e[(e.x>lo)&(e.x<hi)]
        fx=np.polyfit(q.X,q.ex,1); fy=np.polyfit(q.Y,q.ey,1)
        out.append(f'[{lo},{hi}] n{len(q)} x:{fx[1]*1e3:+.1f}mrad {fx[0]:+.3f} y:{fy[1]*1e3:+.1f} {fy[0]:+.3f}')
    print(r,nm or 'map',' | '.join(out))
for nm in ['','_nomap']:
  for ro in ['AD','CD','AB','CB','DA','DC']:
    e=load(ro,nm=nm); base=(e.a>.05)&(e.a<.95)&(abs(e.ry)<60)&(abs(e.rz)<80)&(abs(e.dy/e.L)<2)
    for lab,c in [('.1-.5 x<170',(e.txt>.1)&(e.txt<.5)&(abs(e.xr)<170)),('.1-.6 x<150',(e.txt>.1)&(e.txt<.6)&(abs(e.xr)<150)),('.1-.6 x<120',(e.txt>.1)&(e.txt<.6)&(abs(e.xr)<120))]:
        q=e[base&c]
        if len(q)<60: continue
        print(ro,nm or 'map',lab,'noK',fm(solve3(q,kap=False)),'\n     K',fm(solve3(q)))
