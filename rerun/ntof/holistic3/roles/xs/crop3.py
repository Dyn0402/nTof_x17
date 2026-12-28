import sys,glob; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ear2_room'); from photo import Cam,poses; from PIL import Image,ImageOps,ImageDraw
P=poses(); W=Image.new('RGB',(1800,1200)); Pp='../photos/2026-12-26_zip/'
for i,(n,xy,s) in enumerate((('0810_072340927',None,75),('0810_072343175',None,75),('0810_072335924',(2000,2000),500),('0810_072337037',(1650,2100),500),('0810_072349042',(1500,2000),500),('0810_072354818',(1300,2200),600))):
    f=glob.glob(Pp+f'*{n}*')[0]; a=ImageOps.exif_transpose(Image.open(f)).convert('RGB'); e=Image.open(f)._getexif()
    if xy is None: q,z=Cam(P[n],a.size)([[-14,-36,-8]]); xy=q[0]; print(n,xy,'depth',z,'f',Cam(P[n],a.size).f,'px/mm',Cam(P[n],a.size).f/z)
    print(n,a.size,e.get(41989),e.get(37386),e.get(41988))
    x,y=map(int,xy); b=a.crop((x-s,y-s,x+s,y+s)).resize((600,600),3).point(lambda v:min(255,int(v*1.5))); ImageDraw.Draw(b).text((5,5),f'{n} x0 {x-s} y0 {y-s} f {300/s:.2f}',fill='red'); W.paste(b,((i%3)*600,(i//3)*600))
W.save('crop3.png')
