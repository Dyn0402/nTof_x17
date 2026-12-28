import sys,glob
from PIL import Image,ImageOps,ImageDraw
a=sys.argv[2:]; n=len(a)//5; c=min(4,n); W=Image.new('RGB',(c*490,-(-n//c)*490))
for i in range(n):
    k,x,y,w,h=a[5*i],*map(int,a[5*i+1:5*i+5]); p=glob.glob(f'../photos/2026-12-26_zip/PXL_2026{k}*')[0]; im=ImageOps.exif_transpose(Image.open(p)).convert('RGB').crop((x,y,x+w,y+h)); s=480/max(w,h); im=ImageOps.autocontrast(im.resize((int(w*s),int(h*s)),3).point(lambda v:min(255,int((v/255)**.7*255))),cutoff=.5); d=ImageDraw.Draw(im); st=next(q for q in (10,20,50,100,200,500) if q*s>=55)
    for g in range(-(-x//st)*st,x+w,st): d.line([((g-x)*s,0),((g-x)*s,480)],fill=(0,255,255)); d.text(((g-x)*s+1,1),str(g),fill=(255,0,0))
    for g in range(-(-y//st)*st,y+h,st): d.line([(0,(g-y)*s),(480,(g-y)*s)],fill=(0,255,255)); d.text((1,(g-y)*s+1),str(g),fill=(255,0,0))
    W.paste(im,((i%c)*490,(i//c)*490))
W.save(sys.argv[1])
