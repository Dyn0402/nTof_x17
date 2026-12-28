from cam import *
P=poses(); C0=[-14,-32,-4]
for n in ['0722_081055216','0722_081059546','0722_081100684','0722_081103294','0810_073846167','0810_072340927','0810_072343175']:
    im=full(n); C=Cam(P[n],im.size); u,z=C(C0); print(n,im.size,'f',round(C.f),'uv',u[0].round(),'depth',z.round(),'px/mm',(C.f/z).round(2))
    x,y=u[0]; r=350; im.crop((int(x-r),int(y-r),int(x+r),int(y+r))).resize((1000,1000),3).save(f'_c_{n}.png')
im=full('0810_071953439'); im.crop((1500,900,2600,2000)).save('_c_front.png')
