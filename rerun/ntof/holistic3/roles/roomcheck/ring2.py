import os; os.environ['EAR2_PHOTOS']='../photos'
from meas import *
Q=photo.poses()
def cyl(n,uv,r):
    C=photo.Cam(Q[n],photo.small(n).size); d=C.ray(*uv); a=d[0]**2+d[2]**2; b=2*(C.c[0]*d[0]+C.c[2]*d[2]); c=C.c[0]**2+C.c[2]**2-r*r; D=b*b-4*a*c
    if D<0: return 'miss',C.c
    s=(-b-np.sqrt(D))/2/a; return np.round(C.c+s*d),
f=778/350
print('g lowest white',cyl('0804_070913644',(750+235/f,350+770/f),157.5))
print('g top of white',cyl('0804_070913644',(750+200/f,350+470/f),157.5))
print('g pipe weld line/lower end of dull section',cyl('0804_070913644',(750+300/f,350+290/f),105))
print('h top edge',cyl('0804_070906233',(750+500/f,400+165/f),157.5)); print('h right silhouette',cyl('0804_070906233',(750+617/f,400+250/f),157.5)); print('h low',cyl('0804_070906233',(750+270/f,400+460/f),157.5))
