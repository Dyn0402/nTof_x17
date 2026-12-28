from PIL import Image,ImageOps
import glob
from crop import C
def en(im): return ImageOps.autocontrast(im.convert('RGB').point(lambda v:min(255,int((v/255)**.55*255))),cutoff=1)
W=Image.new('RGB',(2100,2000))
ks=['0301_121418926','0511_174424572','0512_195119553','0515_155315127','0515_155317332']
for i,k in enumerate(ks):
    x,y,h=C[k]; h=int(h*.72); im=Image.open(f'new/{k}.jpg').crop((x-h//2,y-h,x+h//2,y+h)); W.paste(en(im.resize((420,840),3)),(i*420,0))
import capfit as F
for i in range(4):
    (x0,y0),L,R=F.E[i]; p=glob.glob(f'../photos/2026-12-26_zip/*20260722_{F.N[i]}*')[0]
    im=Image.open(p).crop((x0-60,y0-100,x0+220,y0+300)); W.paste(en(im.resize((420,600),3)),(i*420,850))
im=Image.open('../xs/cellzoom.png').convert('RGB'); print(im.size); im.thumbnail((420,840)); W.paste(im,(1680,850)); W.save('new/_cmp.png')
