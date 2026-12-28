import sys
from PIL import Image,ImageDraw,ImageFont
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
def row(L,o,h=700):
    a=[]
    for im,t in L:
        im=im.resize((int(im.size[0]*h/im.size[1]),h)); c=Image.new('RGB',(im.size[0],h+36),'white'); c.paste(im,(0,36)); ImageDraw.Draw(c).text((5,5),t,fill='black',font=F); a.append(c)
    M=Image.new('RGB',(sum(i.size[0]+8 for i in a),h+36),'white'); x=0
    for i in a: M.paste(i,(x,0)); x+=i.size[0]+8
    M.save(o); print(o,M.size)
def f(n,b):
    i=Image.open(n); w,h=i.size; return i.crop([int(q*s) for q,s in zip(b,(w,h,w,h))])
I=lambda n:Image.open('crops/'+n)
row([(f('ph/small/0515_081914503.jpg',(.18,.35,.42,.6)),'15 May'),(f('crops/f19.jpg',(.18,.35,.42,.6)),'15 May, corrected model')],'fig_cylinder_stacks.png')
row([(I('f02.jpg'),'11 February, corrected model')],'fig_feb_overlay.png',1000)
row([(f('crops/z19s.jpg',(0,0,1,1)),'15 May: slot with valve in the Li-PE disc, bare disc and ring')],'fig_disc_slot.png',770)
b=(.84,.6,1,.92)
row([(f('crops/c_0717_090050496_before.jpg',b),'17 July, old'),(f('crops/c_0717_090050496_after.jpg',b),'17 July, corrected')],'fig_cylinder_july.png')
