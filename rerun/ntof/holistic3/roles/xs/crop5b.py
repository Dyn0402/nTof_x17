import glob; from PIL import Image,ImageOps,ImageDraw
def mk(n,L,out):
    a=ImageOps.exif_transpose(Image.open(glob.glob(f'../photos/2026-12-26_zip/*{n}*')[0])).convert('RGB'); W=Image.new('RGB',(1800,1800))
    for i,(k,x,y,s) in enumerate(L):
        b=a.crop((x-s,y-s,x+s,y+s)).resize((900,900),3).point(lambda v:min(255,int(v*1.4))); d=ImageDraw.Draw(b); f=450/s
        for g in range(0,2*s,50): d.line((g*f,0,g*f,900),fill=(0,110,110)); d.line((0,g*f,900,g*f),fill=(0,110,110)); d.text((g*f+1,1),str(x-s+g),fill='cyan'); d.text((1,g*f),str(y-s+g),fill='cyan')
        d.text((400,20),k,fill='red'); W.paste(b,((i%2)*900,(i//2)*900))
    W.save(out)
mk('0810_072335924',(('AB',1776,2832,220),('BC',824,1403,220),('CD',2211,604,220),('AD',2790,2050,220)),'c335.png')
