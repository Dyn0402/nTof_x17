import glob; from PIL import Image,ImageOps,ImageDraw
W=Image.new('RGB',(1800,1000))
for i,(n,x,y,s) in enumerate((('0810_072335924',1885,1960,60),('0810_072337037',1945,2240,60),('0810_072335924',1960,2260,330))):
    a=ImageOps.exif_transpose(Image.open(glob.glob(f'../photos/2026-12-26_zip/*{n}*')[0])).convert('RGB'); w=900 if i==2 else 450
    b=a.crop((x-s,y-s,x+s,y+s)).resize((w,w),3).point(lambda v:min(255,int(v*1.4))); d=ImageDraw.Draw(b); f=w/2/s
    for g in range(0,2*s,10 if i<2 else 50): d.line((g*f,0,g*f,w),fill=(0,110,110)); d.line((0,g*f,w,g*f),fill=(0,110,110)); d.text((g*f+1,1),str(x-s+g),fill='cyan'); d.text((1,g*f),str(y-s+g),fill='cyan')
    W.paste(b,(0,i*460) if i<2 else (500,0))
W.save('crop4b.png')
