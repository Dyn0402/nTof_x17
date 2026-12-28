"""gen_main.py -> stdin of mk.py: main runs. Three targets with the room, the same with the old geometry, the S2 rest source with / without the lead insert, photons."""
import sys
R='room_0801.txt'; J=[]; seed=[1228000]
def add(tag,k,n,a,b,g,room,opt='none'):
    for i in range(k): seed[0]+=1; J.append(f'{tag}_{i:03d} {n} {seed[0]} {a} {b} {g} {room} {opt}')
D=dict(th=(0.001,2,40,1000000),e0=(2,100,12,1000000),e2=(100,1000,12,1000000),e3=(1000,1e4,12,1000000),e4=(1e4,1e5,16,1000000),e5=(1e5,1e6,40,1000000),e6=(1e6,1e7,40,500000),e7=(1e7,1e8,40,250000),e8=(1e8,1e9,30,90000))
for g,s,room,f in(('3he','he',R,1.),('none','no',R,1.),('b4c','b4','room_0801_b4c.txt',.5)):
    for d,(a,b,k,n) in D.items(): add(f'{s}_{d}',max(int(k*f),4),n,a,b,g,room)
O=dict(th=(0.001,2,6,6000000),e0=(2,100,2,6000000),e2=(100,1000,2,6000000),e3=(1000,1e4,2,6000000),e4=(1e4,1e5,2,6000000),e5=(1e5,1e6,4,6000000),e6=(1e6,1e7,4,3000000),e7=(1e7,1e8,4,1500000),e8=(1e8,1e9,4,500000))
for g,s in(('3he','oh'),('none','on')):
    for d,(a,b,k,n) in O.items(): add(f'{s}_{d}',k,n,a,b,g,'none')
H='--halo@%L/src/S2_rest.npy@--gun-start-cm@-126.5'; I='room_0801_ins.txt'
add('rn_no_ins',40,200000,0.001,2e9,'none',I,H); add('rn_no_nopb',40,200000,0.001,2e9,'none',I,H+'@--room-drop@stack'); add('rn_he_ins',30,200000,0.001,2e9,'3he',I,H)
add('rg_no_ins',4,2000000,1e4,2e9,'none',I,H+'@--halo-type@g'); B='--halo@%L/src/S2_beam.npy@--gun-start-cm@-126.5@--halo-type@g'
add('bg_no_ins',6,2000000,1e4,2e9,'none',I,B); add('bg_he_ins',6,2000000,1e4,2e9,'3he',I,B)
print('\n'.join(J))
