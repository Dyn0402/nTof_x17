"""gen_var.py -> variants of the room for thermal beam neutrons (1 meV-2 eV) and the decades 10 keV-1 MeV: one group left out, or its density x 2; 3He and no target"""
J=[]; s=[1240000]; R='room_0801.txt'
V=dict(nopb='--room-drop@pile_pb,stack',nope='--room-drop@pile_pe,lipe',noconc='--room-drop@concrete',nodump='--room-drop@dump',nocab='--room-drop@cables',cab2='--room-scale@cables:2',pvc='--room-cable@pvc',noplas='--room-drop@plastics,bottles,trays',plas2='--room-scale@plastics:2',
 noal='--room-drop@aluminium',nofe='--room-drop@iron',fe2='--room-scale@iron:2',al2='--room-scale@aluminium:2',nopipe='--room-drop@pipe',el2='--room-scale@electronics:2',hyd05='--room-hyd@0.005',wrap19='--wrap-mm@1.9',nols='--no-ls')
for g,t in(('3he','he'),('none','no')):
    for v,o in V.items():
        if v=='wrap19' and g=='none': continue
        for d,(a,b,k) in dict(th=(0.001,2,5),e4=(1e4,1e5,2),e5=(1e5,1e6,4)).items():
            for i in range(k): s[0]+=1; J.append(f'{t}_{v}_{d}_{i:02d} 1000000 {s[0]} {a} {b} {g} {R} {o}')
print('\n'.join(J))
