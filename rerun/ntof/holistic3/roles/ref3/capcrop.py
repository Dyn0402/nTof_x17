from cam import *; from PIL import ImageDraw
# centre (full px), from the crops; upper and lower point picked by eye in _c_all.png, r=350 crop at 660 px
C={'081055216':(1040,2705),'081059546':(1105,2755),'081100684':(1515,2480),'081103294':(1270,1935)}
S=Image.new('RGB',(4*480,2*480))
for q,(n,(x,y)) in enumerate(C.items()):
    im=full('0722_'+n); r=80; c=im.crop((x-r,y-r,x+r,y+r)).resize((960,960),3)
    c=Image.eval(c,lambda v:min(255,int(255*(v/200)**.6))); d=ImageDraw.Draw(c)
    for g in range(0,160,20): d.line((g*6,0,g*6,10),fill='red'); d.line((0,g*6,10,g*6),fill='red'); d.text((g*6+2,10),str(x-r+g),fill='cyan'); d.text((12,g*6-5),str(y-r+g),fill='lime')
    c.save(f'_cap_{n}.png')
