import sys,glob
from PIL import Image,ImageOps,ImageDraw
a=sys.argv[2:]; n=len(a)//4; c=min(4,n); W=Image.new('RGB',(c*490,-(-n//c)*490))
for i in range(n):
    k,x,y,h=a[4*i],*map(int,a[4*i+1:4*i+4]); p=glob.glob(f'../photos/2026-12-26_zip/PXL_2026{k}*')[0]; im=ImageOps.exif_transpose(Image.open(p)).convert('RGB').crop((x-h,y-h,x+h,y+h)).resize((480,480),3); im=ImageOps.autocontrast(im.point(lambda v:min(255,int((v/255)**.65*255))),cutoff=.5); d=ImageDraw.Draw(im); d.text((4,4),f'{k} {x},{y} h{h}',fill=(255,0,0))
    W.paste(im,((i%c)*490,(i//c)*490))
W.save(sys.argv[1])
