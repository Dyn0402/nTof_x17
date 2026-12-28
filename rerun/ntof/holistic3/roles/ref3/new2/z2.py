import capfit as F,glob
from PIL import Image,ImageDraw
W=Image.new('RGB',(4*480,760))
for i in range(4):
    (x0,y0),L,R=F.E[i]; p=glob.glob(f'../photos/2026-12-26_zip/*20260722_{F.N[i]}*')[0]; x,y=x0-10,y0-10; s=4.; im=Image.open(p).convert('RGB').crop((x,y,x+118,y+188)).resize((472,752),3).point(lambda v:min(255,int((v/255)**.6*255))); d=ImageDraw.Draw(im)
    for g in range(-(-x//20)*20,x+118,20): d.line([((g-x)*s,0),((g-x)*s,760)],fill=(0,150,150)); d.text(((g-x)*s+1,1),str(g),fill=(255,0,0))
    for g in range(-(-y//20)*20,y+188,20): d.line([(0,(g-y)*s),(480,(g-y)*s)],fill=(0,150,150)); d.text((1,(g-y)*s+1),str(g),fill=(255,0,0))
    W.paste(im,(i*480,0))
W.save('new2/jul.png')
