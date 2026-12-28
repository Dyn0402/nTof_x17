import sys,glob
from PIL import Image,ImageOps,ImageEnhance
# crop.py photo x0 y0 x1 y1 out [gain]  in 1800 px coords
n,*b=sys.argv[1:6]; out=sys.argv[6]; g=float(sys.argv[7]) if len(sys.argv)>7 else 1
k=n.split('_')[1]; f=(glob.glob(f'ph/2026-12-26_zip/*{k}*')+glob.glob(f'../photos/2026-12-26_zip/*{k}*'))[0]
im=ImageOps.exif_transpose(Image.open(f)).convert('RGB'); r=max(im.size)/1800
im=im.crop([int(float(c)*r) for c in b]); im.thumbnail((1500,1500)); im=ImageEnhance.Brightness(im).enhance(g); im.save('crops/'+out,quality=90)
