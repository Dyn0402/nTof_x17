from PIL import Image,ImageOps,ImageDraw; import json,glob,numpy as np,sys
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ear2_room'); sys.dont_write_bytecode=True; from photo import Cam,poses
P=poses(); W=Image.new('RGB',(1800,1200)); 
for i,n in enumerate(['0722_081055216','0722_081056955','0722_081059546','0722_081103294','0810_071953439']):
    f=glob.glob(f'zip/im/*{n[5:]}*')[0]; a=ImageOps.exif_transpose(Image.open(f)).convert('RGB'); w,h=a.size; k=max(w,h)/1800; e=Image.open(f)._getexif()
    if n in P: u=Cam(P[n],(w,h))([[-14,-30,-6]])[0][0]
    else: u=(w/2,h/2)
    print(n,a.size,u,e.get(41989),e.get(37386),e.get(37382)); s=250 if n in P else 1000
    b=a.crop((int(u[0]-s),int(u[1]-s),int(u[0]+s),int(u[1]+s))).resize((600,600),3); d=ImageDraw.Draw(b); d.text((5,5),f'{n} x0={int(u[0]-s)} y0={int(u[1]-s)} scale {600/2/s}',fill='red'); W.paste(b,((i%3)*600,(i//3)*600))
W.save('crops5.png')
