"""gen_np.py [test] -> stdin of mk.py: no outer aluminium plate; 3He with 2.0 mm wrap and no target (July)"""
import sys
J=[]; seed=[1235000 if len(sys.argv)<2 else 1234900]; M='--mechanics@%L/model/mech_noplate.csv'
E=dict(th=(0.001,2,1000000),e0=(2,100,1000000),e2=(100,1000,1000000),e3=(1000,1e4,1000000),e4=(1e4,1e5,1000000),e5=(1e5,1e6,1000000),e6=(1e6,1e7,500000),e7=(1e7,1e8,250000),e8=(1e8,1e9,90000))
N=dict(h=(100,14,10,10,12,45,14,8,6),n=(180,22,16,16,20,70,28,8,8)) if len(sys.argv)<2 else dict(h=(1,0,0,0,0,1,0,0,0),n=(1,0,0,0,0,1,0,0,0))
for k,(g,room,opt) in dict(h=('3he','room_0801_np.txt','--wrap-mm@2.0@'+M),n=('none','room_0709_np.txt','--no-ls@--july@10.25,4,-2@'+M)).items():
    for (d,(a,b,n)),c in zip(E.items(),N[k]):
        for i in range(c): seed[0]+=1; J.append(f'np{k}_{d}_{i:03d} {n} {seed[0]} {a} {b} {g} {room} {opt}')
print('\n'.join(J))
