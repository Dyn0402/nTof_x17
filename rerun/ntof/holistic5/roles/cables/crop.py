"""crop.py sheet OUT files... | crop OUT file x0 y0 x1 y1 (fractions) [maxside]"""
import sys; from PIL import Image,ImageDraw,ImageOps
if sys.argv[1]=='sheet':
    f=sys.argv[3:]; n=6; s=300; im=Image.new('RGB',(n*s,-(-len(f)//n)*s))
    for i,a in enumerate(f):
        p=ImageOps.exif_transpose(Image.open(a)); p.thumbnail((s-4,s-4)); im.paste(p,(i%n*s,i//n*s)); ImageDraw.Draw(im).text((i%n*s+4,i//n*s+4),a.split('/')[-1][:14],fill=(255,0,0))
    im.save(sys.argv[2],quality=80)
else:
    p=ImageOps.exif_transpose(Image.open(sys.argv[3])); W,H=p.size; x0,y0,x1,y1=map(float,sys.argv[4:8]); m=int(sys.argv[8]) if len(sys.argv)>8 else 1500
    c=p.crop((int(x0*W),int(y0*H),int(x1*W),int(y1*H))); print(W,H,c.size); c.thumbnail((m,m)); c.save(sys.argv[2],quality=88)
