"""gen_b4n.py -> stdin of mk.py: B4C, measured holder, disc 23 mm off axis at y -28 mm (fastdata), no outer aluminium plate"""
E=dict(th=(0.001,2,1000000,230),e0=(2,100,1000000,25),e2=(100,1000,1000000,18),e3=(1000,1e4,1000000,18),e4=(1e4,1e5,1000000,22),e5=(1e5,1e6,1000000,70),e6=(1e6,1e7,500000,24),e7=(1e7,1e8,250000,8),e8=(1e8,1e9,90000,6))
s=1237000
for d,(a,b,n,c) in E.items():
    for i in range(c): s+=1; print(f'b4n_{d}_{i:03d} {n} {s} {a} {b} b4c r3_b4n.txt --slab-radius@30.25@--slab-pos@-23,-28,1.3@--mechanics@%L/model/mech_noplate.csv')
