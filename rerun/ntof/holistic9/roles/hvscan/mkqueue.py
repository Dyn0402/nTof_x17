import re,collections
F=[l.split() for l in open('allfiles.txt')]; nh={l.split('/')[0]+'/'+l.split('/')[1] for l in open('nhfiles.txt')}
A=collections.defaultdict(dict)
for s,p in F:
    m=re.match(r'(run_\d+)/([^/]+)/decoded_root/.*_datrun_(\S+)_(\d{3})_(\d\d)\.root$',p)
    if m and int(s)>2e6: A[(m[1],m[2],m[3]+'_'+m[4])][int(m[5])]=(int(s),p)
subs=collections.defaultdict(list)
for k in sorted(A):
    if len(A[k])==8 and min(v[0] for v in A[k].values())>5e7 or (k[0]=='run_161' and len(A[k])==8 and k[2].endswith('000')): subs[k[:2]].append(k[2])
print({r:sum(k[0]==r for k in subs) for r in {k[0] for k in subs}})
Q=[]
def add(r,s,idx):
    L=subs[(r,s)]
    for i in idx:
        if i<len(L) and (r,s,L[i]) not in Q: Q.append((r,s,L[i]))
for r,s in subs:
    if r=='run_161': add(r,s,[0])
S76=[k for k in subs if k[0]=='run_76']; m76=[k for k in S76 if '/'.join(k) in nh]; u560=[k for k in S76 if 'dr700_ri4' in k[1]]
for k in m76: add(*k,[1])
for k in u560: add(*k,[1])
for k in [('run_77','stat090_0000'),('run_77','stat090_0003'),('run_79','stat090_0001'),('run_79','stat090_0010'),('run_104','stat090_0004'),('run_145',None),('run_162','stat090_0003')]:
    L=[q for q in subs if q[0]==k[0]]; q=k if k in subs else L[len(L)//2]; add(*q,[2])
for k in m76: add(*k,[4])
for k in u560: add(*k,[4])
for k in m76: add(*k,[2])
for r in ('run_71','run_75'):
    for k in subs:
        if k[0]==r and '/'.join(k) in nh: add(*k,[0,1])
for k in m76: add(*k,[3])
with open('queue.txt','w') as f:
    for q in Q:
        for feu in range(1,9): f.write(' '.join([*q,str(feu),A[q][feu][1]])+'\n')
print(len(Q),'acquisitions',sum(A[q][f][0] for q in Q for f in range(1,9))/1e9,'GB')
