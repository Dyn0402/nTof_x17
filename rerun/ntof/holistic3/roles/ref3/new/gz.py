"""grid zoom: gz.py out key x0 y0 w h [key x0 y0 w h ...]; tiles 480 px, full-res coordinates on grid"""
import sys
from PIL import Image,ImageDraw,ImageOps
a=sys.argv[2:]; n=len(a)//5; c=min(4,n); T=490; W=Image.new('RGB',(c*T,-(-n//c)*T))
for i in range(n):
    k,x,y,w,h=a[5*i],*map(int,a[5*i+1:5*i+5]); s=480/max(w,h); im=ImageOps.autocontrast(Image.open(k+'.jpg').crop((x,y,x+w,y+h)),cutoff=1).resize((int(w*s),int(h*s)),3); d=ImageDraw.Draw(im)
    st=next(q for q in (10,20,50,100,200) if q*s>=55)
    for g in range(-(-x//st)*st,x+w,st): d.line([((g-x)*s,0),((g-x)*s,480)],fill=(0,255,255)); d.text(((g-x)*s+1,1),str(g),fill=(255,0,0))
    for g in range(-(-y//st)*st,y+h,st): d.line([(0,(g-y)*s),(480,(g-y)*s)],fill=(0,255,255)); d.text((1,(g-y)*s+1),str(g),fill=(255,0,0))
    W.paste(im,((i%c)*T,(i//c)*T))
W.save(sys.argv[1])
