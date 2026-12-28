"""cornersN.py PHOTO -- 420-px windows round the four projected inner top corners -> corners_PHOTO.png"""
import sys,glob; sys.dont_write_bytecode=True; from od4 import C; from PIL import Image,ImageOps,ImageDraw
n=sys.argv[1]; im=ImageOps.exif_transpose(Image.open(glob.glob(f'zip/im/*{n}*')[0])).convert('RGB').point(lambda v:min(255,int(v*1.3))); W=Image.new('RGB',(1600,1600)); q=204.4
for i,(k,x,z) in enumerate((('BC',-q,-q),('AB',-q,q),('AD',q,q),('CD',q,-q))):
    u,v=C[n]([[x,220,z]])[0][0]; o=(int(u)-210,int(v)-210); a=im.crop((*o,o[0]+420,o[1]+420)).resize((800,800),3); d=ImageDraw.Draw(a); f=800/420
    for g in range(0,420,50): d.text((g*f+2,2),str(o[0]+g),fill='cyan'); d.text((2,g*f+2),str(o[1]+g),fill='cyan'); d.line((g*f,0,g*f,800),fill=(0,90,90)); d.line((0,g*f,800,g*f),fill=(0,90,90))
    d.ellipse((396,396,404,404),outline='red'); d.text((380,30),k,fill='red'); W.paste(a,((i%2)*800,(i//2)*800))
W.save(f'corners_{n}.png')
