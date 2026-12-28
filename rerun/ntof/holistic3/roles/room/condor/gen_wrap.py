"""gen_wrap.py -> 2.0 mm wrap on the drawn liner (barrel 25.2 mm), 3He: with the room, and in the old geometry"""
J=[]; s=[1250000]; D=dict(th=(0.001,2,40,1000000),e0=(2,100,8,1000000),e2=(100,1000,8,1000000),e3=(1000,1e4,8,1000000),e4=(1e4,1e5,10,1000000),e5=(1e5,1e6,30,1000000),e6=(1e6,1e7,12,500000),e7=(1e7,1e8,10,250000),e8=(1e8,1e9,8,90000))
def add(t,k,n,a,b,r):
    for i in range(k): s[0]+=1; J.append(f'{t}_{i:03d} {n} {s[0]} {a} {b} 3he {r} --wrap-mm@2.0')
for d,(a,b,k,n) in D.items(): add('w20_'+d,k,n,a,b,'room_0801.txt')
add('ow20_th',6,6000000,0.001,2,'none'); add('ow20_e5',2,6000000,1e5,1e6,'none')
print('\n'.join(J))
