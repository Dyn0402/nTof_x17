from PIL import Image,ImageOps,ImageDraw; import glob
P='../photos/2026-12-26_zip/'
W=Image.new('RGB',(2000,2000))
for i,(n,x,y,s,f) in enumerate((('0810_073846167',1722,2567,200,5),('0810_073846167',1507,1172,200,5),('0810_071953439',1330,1870,250,4),('0722_081056955',1210,2640,200,5))):
    a=ImageOps.exif_transpose(Image.open(glob.glob(P+f'*{n}*')[0])).convert('RGB'); e=Image.open(glob.glob(P+f'*{n}*')[0])._getexif(); print(n,{k:e.get(k) for k in(33434,33437,34855,37386,41989,37382,41988)})
    b=a.crop((x-s,y-s,x+s,y+s)).resize((1000,1000),3); d=ImageDraw.Draw(b)
    for g in range(0,2*s,50): d.text((g*f+2,2),str(x-s+g),fill='cyan'); d.text((2,g*f+2),str(y-s+g),fill='cyan')
    d.text((300,20),n,fill='red'); W.paste(b,((i%2)*1000,(i//2)*1000))
W.save('new4.png')
