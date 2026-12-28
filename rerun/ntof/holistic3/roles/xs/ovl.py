"""ovl.py -- chamber edges (top y=220, bottom y=-220) with the fitted pose on the photo -> ovl.png"""
import numpy as np,json,pose as Q; from PIL import Image,ImageOps,ImageDraw
im=ImageOps.exif_transpose(Image.open('ph/2026-12-26_zip/PXL_20260722_081100684.jpg')).convert('RGB'); im=im.point(lambda v:min(255,int(v*1.5))); d=ImageDraw.Draw(im); V=json.load(open('pose.json'))
def L(v,a,b,c): X=np.linspace(a,b,20); u,z=Q.proj(np.array(v),X); d.line([tuple(p) for p in u],fill=c,width=3)
q=204.6
for n,c in(('EXIF +-2 %','cyan'),('fixed 0.98','magenta')):
    v=V[n]
    for y in(220,-220):
        for a,b in(((-q,-q),(-q,q)),((-q,q),(q,q)),((q,q),(q,-q)),((q,-q),(-q,-q))): L(v,(a[0],y,a[1]),(b[0],y,b[1]),c)
im.crop((300,1000,2900,3700)).resize((1300,1350)).save('ovl.png')
