import sys
from PIL import Image,ImageDraw
B={'0515_155315127':(1440,1510,200,610),'0515_155317332':(1860,1665,160,470),'0301_121418926':(1820,1690,400,680),'0512_195119553':(520,2450,210,620),'0511_174424572':(1450,1440,170,340),'0517_154341600':(2100,1510,140,330)}
ks=sys.argv[2:]; W=Image.new('RGB',(sum(int(B[k][2]*3.2)+10 for k in ks),int(max(B[k][3] for k in ks)*3.2))); p=0; s=3.2
for k in ks:
    x,y,w,h=B[k]; im=Image.open(k+'.jpg').crop((x,y,x+w,y+h)).resize((int(w*s),int(h*s)),3).point(lambda v:min(255,int((v/255)**.6*255))); d=ImageDraw.Draw(im)
    for g in range(-(-x//20)*20,x+w,20): d.line([((g-x)*s,0),((g-x)*s,3000)],fill=(0,160,160)); d.text(((g-x)*s+1,1),str(g),fill=(255,0,0))
    for g in range(-(-y//20)*20,y+h,20): d.line([(0,(g-y)*s),(3000,(g-y)*s)],fill=(0,160,160)); d.text((1,(g-y)*s+1),str(g),fill=(255,0,0))
    W.paste(im,(p,0)); p+=im.width+10
W.save(sys.argv[1]); print(W.size)
