from PIL import Image,ImageDraw
import os
D=os.path.dirname(os.path.abspath(__file__))
C={'0301_121418926':(1995,1800,420),'0511_174407626':(1740,1190,260),'0511_174424572':(1554,1570,260),'0512_195119553':(594,2734,420),'0515_155315127':(1537,1808,320),'0515_155317332':(1936,1893,300),'0517_154341600':(2156,1400,280)}
W=Image.new('RGB',(2000,1040))
for i,(k,(x,y,h)) in enumerate(C.items()):
    im=Image.open(f'{D}/{k}.jpg').crop((x-h,y-h,x+h,y+h)).resize((500,500),3)
    ImageDraw.Draw(im).text((5,5),f'{k} c{x},{y} h{h}',fill=(255,0,0)); W.paste(im,((i%4)*500,(i//4)*520))
W.save(D+'/_crops.png')
