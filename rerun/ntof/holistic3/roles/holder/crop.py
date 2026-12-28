import sys,glob
from PIL import Image,ImageOps
# crop.py pattern out x0 y0 x1 y1 scale
p,o,x0,y0,x1,y1,s=sys.argv[1:8]
B='/media/ucla/work/ntof_pass2/holistic3/'
f=[q for q in glob.glob(B+'photos_new/full/*')+glob.glob(B+'photos/2026-12-26_zip/*') if p in q][0]
im=ImageOps.exif_transpose(Image.open(f)); print(f,im.size,{k:im.getexif().get_ifd(0x8769).get(k) for k in(37386,41989,41988,37382,33437,33434,34855)})
im=im.crop(tuple(map(int,(x0,y0,x1,y1)))); s=float(s); im=im.resize((int(im.width*s),int(im.height*s)),Image.LANCZOS); im.save(o,quality=93)
