"""svgpaths.py -- list long polylines of a pdftocairo svg page (stroke colour, points, bbox)"""
import re,sys,numpy as np
def paths(f):
    s=open(f).read(); out=[]
    for m in re.finditer(r'<path ([^>]*)/>',s):
        a=m[1]; d=re.search(r' d="([^"]*)"',' '+a); 
        if not d: continue
        st=re.search(r'stroke="([^"]*)"',a); tr=re.search(r'transform="matrix\(([^)]*)\)"',a); fl=re.search(r'fill="([^"]*)"',a)
        M=np.array([float(x) for x in re.split('[ ,]+',tr[1])]) if tr else np.array([1,0,0,1,0,0.])
        for sub in d[1].split('M')[1:]:
            p=np.array(re.findall(r'-?[\d.]+',sub),float); p=p[:len(p)//2*2].reshape(-1,2)
            q=np.c_[M[0]*p[:,0]+M[2]*p[:,1]+M[4],M[1]*p[:,0]+M[3]*p[:,1]+M[5]]; out.append((st[1] if st else None,fl[1] if fl else None,q))
    return out
if __name__=='__main__':
    for i,(c,fl,q) in enumerate(paths(sys.argv[1])):
        if len(q)>=int(sys.argv[2]): print(i,c,fl,len(q),q.min(0).round(1),q.max(0).round(1))
