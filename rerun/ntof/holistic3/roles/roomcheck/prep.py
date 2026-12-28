import glob,shutil,os
from PIL import Image,ImageOps
for f in glob.glob('../photos_new/full/*.jpg'):
    b=os.path.basename(f); s=b.split('_'); n=s[1][4:]+'_'+s[2].split('.')[0]
    im=ImageOps.exif_transpose(Image.open(f)).convert('RGB'); e=Image.open(f)._getexif() or {}
    shutil.copy(f,'ph/2026-12-26_zip/'+b); im.thumbnail((1800,1800)); im.save(f'ph/small/{n}.jpg',quality=90); print(n,im.size,'f35',e.get(41989),'zoom',e.get(41988),e.get(272))
