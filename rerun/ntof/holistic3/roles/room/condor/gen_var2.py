"""gen_var2.py -> stdin of mk.py: only the two variants that can change the conclusion on P2"""
J=[]; seed=[1232000]
def add(tag,k,n,a,b,g,room,opt):
    for i in range(k): seed[0]+=1; J.append(f'{tag}_{i:03d} {n} {seed[0]} {a} {b} {g} {room} {opt}')
D=dict(th=(0.001,2,25,1000000),e0=(2,100,5,1000000),e2=(100,1000,4,1000000),e3=(1000,1e4,4,1000000),e4=(1e4,1e5,5,1000000),e5=(1e5,1e6,12,1000000),e6=(1e6,1e7,8,500000))
for d,(a,b,k,n) in D.items(): add('b4h_'+d,k,n,a,b,'b4c','r3_b4h.txt','--slab-radius@30.25@--slab-pos@-22,-35,1.3')
for d in('th','e0','e5'): a,b,k,n=D[d]; add('cov_'+d,k,n,a,b,'3he','r3_cov.txt','--wrap-mm@2.0')
print('\n'.join(J))
