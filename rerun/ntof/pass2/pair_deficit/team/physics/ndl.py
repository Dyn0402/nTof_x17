t=open('al27_fs.txt').read().split(); i=0
# header: repFlag, targetMass, nDiscrete; per gamma: disType, energy, nEnergies(4)... interpolation block, (E, mult) pairs
i=3; G=[]
n=int(t[2])
for _ in range(n):
    dis=int(t[i]); E=float(t[i+1]); np_=int(t[i+2]); nr=int(t[i+3]); i+=4+2*nr
    v=[float(x) for x in t[i:i+2*np_]]; i+=2*np_; G.append((E/1e6,v[1],dis))
s=sum(e*m for e,m,_ in G); print(n,'mult',sum(m for _,m,_ in G),'sum E*m',s)
for e,m,d in sorted(G,reverse=True)[:12]: print(e,m,d)
print('mult E>5',sum(m for e,m,_ in G if e>5),'E>3',sum(m for e,m,_ in G if e>3)); print(t[i:i+40])
