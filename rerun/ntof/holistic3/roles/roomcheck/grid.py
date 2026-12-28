# grid.py photo x0 y0 x1 y1 out [step] : crop with labelled grid in 1800 px coordinates
import sys,glob
from PIL import Image,ImageOps,ImageDraw
n=sys.argv[1]; x0,y0,x1,y1=map(float,sys.argv[2:6]); st=int(sys.argv[7]) if len(sys.argv)>7 else 50
k=n.split('_')[1]; f=(glob.glob(f'ph/2026-12-26_zip/*{k}*')+glob.glob(f'../photos/2026-12-26_zip/*{k}*'))[0]
im=ImageOps.exif_transpose(Image.open(f)).convert('RGB'); r=max(im.size)/1800
im=im.crop([int(c*r) for c in (x0,y0,x1,y1)]); s=1400/max(im.size); im=im.resize([int(c*s) for c in im.size]); k=s*r; D=ImageDraw.Draw(im,'RGBA')
for x in range(int(x0//st+1)*st,int(x1)+1,st): D.line([((x-x0)*k,0),((x-x0)*k,im.size[1])],fill=(0,255,255,90)); D.text(((x-x0)*k+2,2),str(x),fill='red',stroke_width=1,stroke_fill='white')
for y in range(int(y0//st+1)*st,int(y1)+1,st): D.line([(0,(y-y0)*k),(im.size[0],(y-y0)*k)],fill=(0,255,255,90)); D.text((2,(y-y0)*k+2),str(y),fill='red',stroke_width=1,stroke_fill='white')
im.save('crops/'+sys.argv[6],quality=88)
