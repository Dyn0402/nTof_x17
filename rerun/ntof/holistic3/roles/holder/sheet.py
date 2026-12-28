import sys,glob
from PIL import Image,ImageOps,ImageDraw
B='/media/ucla/work/ntof_pass2/holistic3/photos/2026-12-26_zip/'
fs=sorted(glob.glob(B+sys.argv[1])); n=int(sys.argv[3]); W=int(sys.argv[4])
ims=[]
for f in fs:
    im=ImageOps.exif_transpose(Image.open(f)); im.thumbnail((W,W)); ImageDraw.Draw(im).text((5,5),f.split('PXL_2026')[-1],fill='red'); ims.append(im)
R=(len(ims)+n-1)//n; H=max(i.height for i in ims); S=Image.new('RGB',(n*W,R*H))
for k,i in enumerate(ims): S.paste(i,((k%n)*W,(k//n)*H))
S.save(sys.argv[2],quality=88)
