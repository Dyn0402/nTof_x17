from PIL import Image,ImageOps,ImageDraw; import glob
P='../photos/2026-12-26_zip/'
W=Image.new('RGB',(2000,2000))
for i,(n,c,s) in enumerate((('0810_071953439',(2180,1900),0),('0810_073846167',(1500,1600),0),('0722_081056955',(1700,2650),0),('0810_072335924',(1500,2000),0))):
    a=ImageOps.exif_transpose(Image.open(glob.glob(P+f'*{n}*')[0])).convert('RGB'); print(n,a.size); a.thumbnail((1000,1000)); W.paste(a,((i%2)*1000,(i//2)*1000)); ImageDraw.Draw(W).text(((i%2)*1000+5,(i//2)*1000+5),n,fill='red')
W.save('big4.png')
