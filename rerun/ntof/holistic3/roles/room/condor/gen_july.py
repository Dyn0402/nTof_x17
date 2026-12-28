"""gen_july.py -> no target with the arrangement and the room of 10 July (NO liquid cells; bars 462 mm from the axis, 20 mm below the wall centre; room of 9 July, before the MArEx target); the same without room"""
J=[]; s=[1260000]; O='--no-ls@--july@10.25,4,-2'; D=dict(th=(0.001,2,40,1000000),e0=(2,100,8,1000000),e2=(100,1000,8,1000000),e3=(1000,1e4,8,1000000),e4=(1e4,1e5,10,1000000),e5=(1e5,1e6,30,1000000),e6=(1e6,1e7,12,500000),e7=(1e7,1e8,10,250000),e8=(1e8,1e9,8,90000))
def add(t,k,n,a,b,r,O=O):
    for i in range(k): s[0]+=1; J.append(f'{t}_{i:03d} {n} {s[0]} {a} {b} none {r} {O}')
for d,(a,b,k,n) in D.items(): add('jn_'+d,k,n,a,b,'room_0709.txt')
add('ojn_th',5,6000000,0.001,2,'none'); add('ojn_e5',2,6000000,1e5,1e6,'none'); add('jn440_th',10,1000000,0.001,2,'room_0709.txt','--no-ls@--july@8.05,4,-2'); print('\n'.join(J))
