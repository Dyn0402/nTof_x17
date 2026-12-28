import sys,glob
from PIL import Image,ImageOps,ImageDraw
out=sys.argv[1]; ks=sys.argv[2:]; c=min(4,len(ks)); W=Image.new('RGB',(c*490,-(-len(ks)//c)*640))
for i,k in enumerate(ks):
    p=glob.glob(f'../photos/2026-12-26_zip/PXL_2026{k}*')[0]; im=ImageOps.exif_transpose(Image.open(p)); s=im.size; im.thumbnail((485,630)); ImageDraw.Draw(im).text((4,4),f'{k} {s}',fill=(255,0,0)); W.paste(im,((i%c)*490,(i//c)*640))
W.save(out)
