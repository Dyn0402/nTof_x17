import sys
from PIL import Image,ImageDraw,ImageOps
a=sys.argv[2:]; n=len(a)//5; L=[]
for i in range(n):
    k,x,y,w,h=a[5*i],*map(int,a[5*i+1:5*i+5]); v=h>w; s=1900/max(w,h); im=ImageOps.autocontrast(Image.open(k+'.jpg').crop((x,y,x+w,y+h)),cutoff=1).resize((int(w*s),int(h*s)),3); d=ImageDraw.Draw(im); st=50 if s>1 else 100
    for g in range(-(-x//st)*st,x+w,st): d.line([((g-x)*s,0),((g-x)*s,2000)],fill=(0,255,255)); d.text(((g-x)*s+1,1),str(g),fill=(255,0,0))
    for g in range(-(-y//st)*st,y+h,st): d.line([(0,(g-y)*s),(2000,(g-y)*s)],fill=(0,255,255)); d.text((1,(g-y)*s+1),str(g),fill=(255,0,0))
    L.append(im)
if v: W=Image.new('RGB',(sum(m.width+8 for m in L),1900)); p=0
else: W=Image.new('RGB',(1900,sum(m.height+8 for m in L))); p=0
for m in L:
    W.paste(m,(p,0) if v else (0,p)); p+=(m.width if v else m.height)+8
W.save(sys.argv[1])
