from PIL import Image,ImageOps
import numpy as np
T=[('0515_155315127',(1539,1529),(1548,2100)),('0515_155317332',(1948,1679),(1940,2118)),('0512_195119553',(572,2470),(622,3042)),('0301_121418926',(2065,1510),(1893,2080)),('0511_174424572',(1540,1460),(1561,1768)),('0517_154341600',(2163,1262),(2170,1570))]
W=Image.new('RGB',(7*280,760)); L=600
def put(im,a,b,i):
    a,b=np.array(a,float),np.array(b,float); u=(b-a)/L; n=np.array([u[1],-u[0]])  # out x -> right
    o=a-u*80-n*140; W.paste(ImageOps.autocontrast(im.transform((275,760),Image.AFFINE,(n[0],u[0],o[0],n[1],u[1],o[1]),3).point(lambda v:min(255,int((v/255)**.6*255))),cutoff=1),(i*280,0))
g=Image.open('../../xs/cellzoom.png').convert('RGB'); s=4
put(g,((161-160)*s+4,(132-60)*s),((610-160)*s,(143-60)*s),0)
for i,(k,a,b) in enumerate(T): put(Image.open(k+'.jpg'),a,b,i+1)
W.save('_cmp2.png')
