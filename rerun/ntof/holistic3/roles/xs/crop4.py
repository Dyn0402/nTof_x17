"""crop4.py -- corners of the chamber square in 0722_081100684 at full resolution. -> corners.png"""
from PIL import Image,ImageOps,ImageDraw
im=ImageOps.exif_transpose(Image.open('ph/2026-12-26_zip/PXL_20260722_081100684.jpg')).convert('RGB'); s=3000/1350
C=dict(BC=(565,555),AB=(130,1120),AD=(1045,1590),CD=(1270,830)); W=Image.new('RGB',(1600,1600))
for i,(n,(u,v)) in enumerate(C.items()):
    a=im.crop((int(u*s-200),int(v*s-200),int(u*s+200),int(v*s+200))).resize((800,800),3); d=ImageDraw.Draw(a)
    for k in range(0,400,50): d.text((k*2+2,2),str(int(u*s-200)+k),fill='cyan'); d.text((2,k*2+2),str(int(v*s-200)+k),fill='cyan'); d.line((k*2,0,k*2,8),fill='cyan'); d.line((0,k*2,8,k*2),fill='cyan')
    d.text((350,20),n,fill='red'); W.paste(a,((i%2)*800,(i//2)*800))
W.save('corners.png')
