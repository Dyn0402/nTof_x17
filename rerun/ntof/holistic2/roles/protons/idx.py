import sys,struct,re,collections
b=open(sys.argv[1],'rb').read(); print(len(b))
c=collections.Counter(re.findall(rb'(RCTR|MODH|EVEH|ADDH|INDX|BEAM|INFO|SLOW|ACQC|EOF )',b)); print(c)
def addh(p):
    rev,res,n=struct.unpack_from('<III',b,p+4); q=p+16; e=p+16+4*n; o=[]
    while q<e and q+72<len(b):
        nm=b[q:q+64].split(b'\0')[0].decode('latin1'); ty,rp=struct.unpack_from('<II',b,q+64); q+=72
        sz={0:1,1:4,2:8,3:4,4:8}.get(ty)
        if sz is None or rp>1e6: o.append(('?',ty,rp)); break
        d=b[q:q+sz*rp]; v=d.split(b'\0')[0].decode('latin1') if ty==0 else struct.unpack('<%d%s'%(rp,{1:'i',2:'q',3:'f',4:'d'}[ty]),d); o.append((nm,ty,rp,v if ty==0 else v[:4])); q+=sz*rp; q+=(-sz*rp)%4
    return o
i=[m.start() for m in re.finditer(b'ADDH',b)]
print(b[:300])
for x in addh(i[0]): print(x)
print('...'); 
for x in addh(i[200]): print(x)
j=[m.start() for m in re.finditer(b'EVEH',b)]
for k in (0,1,2,3): 
    p=j[k]; print(b[p:p+100]); print(struct.unpack_from('<20i',b,p+4), struct.unpack_from('<d f',b,p+48))
