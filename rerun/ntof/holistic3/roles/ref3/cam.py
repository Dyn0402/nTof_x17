import sys,json,glob
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ear2_room')
Z=Path('/media/ucla/work/ntof_pass2/holistic3/photos/2026-12-26_zip')
H=Path('/home/dylan/PycharmProjects/nTof_x17/ear2_room')
def full(n):
    k=n.split('_')[1]; return Image.open(glob.glob(f'{Z}/*{k}*')[0]).convert('RGB')
def poses():
    P={}
    for f in ['poses_floor','poses_room','poses_update']:
        for q in json.loads((H/f'parts/{f}.json').read_text()): P[q['photo']]=q
    return P
class Cam:
    """pinhole + k1 (r in units of f), full-res pixels"""
    def __init__(s,q,wh):
        s.w,s.h=wh; s.c=np.array(q['cam'],float); f=np.array(q['look_at'],float)-s.c; f/=np.linalg.norm(f)
        r=np.cross(f,q['up']); r/=np.linalg.norm(r); s.R=np.array([r,-np.cross(r,f),f]); s.f=s.h/2/np.tan(np.radians(q['vfov_deg'])/2); s.k=q.get('k1',0)
    def __call__(s,X):
        q=(np.atleast_2d(X)-s.c)@s.R.T; x=q[:,:2]/q[:,2:]; r2=(x**2).sum(1)[:,None]
        return np.array([s.w/2,s.h/2])+s.f*x*(1+s.k*r2), q[:,2]
