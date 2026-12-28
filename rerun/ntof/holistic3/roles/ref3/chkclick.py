import json,sys,numpy as np; sys.path.insert(0,'.')
from ba5 import *; from cam import full
from PIL import Image,ImageDraw
N=['0722_081055216','0722_081056955','0722_081059546','0722_081100684']
ck=json.load(open('clicks0.json')); b=np.load('b5_a.npz'); cam=(b['c'],b['pp'],float(b['f']),b['k']); X,a,uv,j=triall(cam,ck); p=proj(cam[0][a],cam[1][a],cam[2],cam[3],X[j])[0]
S=Image.new('RGB',(4*400,3*400)); I=[full(n) for n in N]
for q in range(len(a)):
    print(j[q],a[q],uv[q].round(0),(p[q]-uv[q]).round(1)); u=uv[q]; r=80; c=I[a[q]].crop((int(u[0]-r),int(u[1]-r),int(u[0]+r),int(u[1]+r))).resize((400,400),3); d=ImageDraw.Draw(c); d.ellipse((195,195,205,205),outline='red'); S.paste(c,(400*a[q],400*j[q]))
S.save('_chk.png')
