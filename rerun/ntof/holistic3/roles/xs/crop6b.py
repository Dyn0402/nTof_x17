import sys; sys.dont_write_bytecode=True
exec(open('crop5b.py').read().split("mk('0810_072335924'")[0])
from PIL import Image as I
a=ImageOps.exif_transpose(I.open(glob.glob('../photos/2026-12-26_zip/*0810_072337037*')[0])).convert('RGB'); a.resize((900,1200)).save('t337.png')
a=ImageOps.exif_transpose(I.open(glob.glob('../photos/2026-12-26_zip/*0810_072354818*')[0])).convert('RGB'); b=I.new('RGB',(1800,1200)); b.paste(I.open('t337.png'),(0,0)); b.paste(a.resize((900,1200)),(900,0)); b.save('t2.png')
