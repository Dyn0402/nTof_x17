import json,numpy as np
S={}; W={}; A=[]
def s(i,w,**k): S[i]=k; W[i]=w
th=np.radians
stk="0515_081914503 (fit), 0222_163245319, 0517_154341600, 0810_091300525"
drop={"room_drum1":"Not an empty drum: a solid stack of white slabs, see rc_stack1.","room_drum2":"See rc_stack2.","room_pallet1":"Both stacks stand on one pallet, see rc_pallet.","room_pallet2":"See rc_pallet."}
for n,z in ((1,3468),(2,4094)):
    A.append(dict(id=f"rc_stack{n}",name=f"Stack of 4-5 machined white plastic discs, north-east corner, {n} of 2",group="furniture",shape="cyl",r=312,h=500,pos=[1165,-1110,z],material="PE",density=0.95,confidence="photo",size_err_mm=40,pos_err_mm=120,source=stk,color="#ecebe3",note="Replaces an empty drum of 5.6 kg. Solid discs with blind holes and bolts, 145 kg +- 15 %. Polyethylene is inferred from the look. Boron or lithium content is not known."))
A.append(dict(id="rc_pallet",name="Black plastic pallet under the two stacks",group="furniture",shape="box",size=[800,150,1200],pos=[1185,-1435,3790],material="PE",density=0.15,confidence="photo",size_err_mm=60,pos_err_mm=120,source=stk,color="#1f2022",note="One pallet, not two. Hollow; 20 kg assumed for a plastic pallet of 800 x 1200 mm."))
s("photo_yellow_cylinder","End face measured in 0515_081914503: 487 mm high, 509 mm wide, centre nearer the wall.",shape="tube",r=245,r_in=41,r_out=245,pos=[1900,-1142,3217],size_err_mm=30,pos_err_mm=100,source="0515_081914503, 0810_073843910, 0717_090049294",note="End face at z = 2467 (cradle corner on the floor in two photos; 0717_090050496 would put it near 2235), diameter 490 +- 30 mm, bore 82 +- 6 mm (end face only; assumed to go through). MATERIAL NOT KNOWN: polyethylene is drawn (261 kg for 1500 mm); steel would be 2200 kg and is possible, the end face has rust stains round the bore. Run both. Length 1500 mm is a lower limit: the far end is not seen.")
a=[th(x) for x in np.linspace(15,-195,24)]
ring=[[round(260*np.cos(t),1),round(260*np.sin(t),1)] for t in a]+[[round(248*np.cos(t),1),round(248*np.sin(t),1)] for t in a[::-1]]
s("room_cylinder_mats","Follows the new diameter and place of the cylinder.",poly=ring,pos=[1900,-1142,2467],source="0717_090050496, 0717_090049294, 0810_073843910, 0515_081914503",note="Yellow covers with eyelets and a printed text that ends in 'M2', as lead-wool blankets are labelled by mass per area. Lead is an inference. 12 mm at density 4 stands for 48 kg/m2, assumed.")
for i,z in ((1,2467),(2,3607)): s(f"room_cylinder_foot{i}","Foot corners measured in 0515_081914503: x 1574 and 2174.",size=[600,123,10],pos=[1874,-1448.5,z],pos_err_mm=60)
s("photo_gas_panel","Two photos (0211_095657292 and 0810_072340927): height 409 and 412 mm, not 460. The two photos put the centre at y = -70 and -111; the mean is used.",size=[694,410,60],pos=[566,-90,-2360],size_err_mm=20,pos_err_mm=50,source="0211_095657292, 0810_072340927, 0708_165113952")
for i,y,h in (("bottom",-602,2),("front",-529,144),("back",-529,144),("s",-529,144),("n",-529,144)):
    z={"bottom":-2235,"front":-2084,"back":-2386}.get(i,-2235); x={"s":299,"n":881}.get(i,590)
    sz={"bottom":[580,2,300],"front":[580,144,2],"back":[580,144,2]}.get(i,[2,144,300])
    s(f"room_bubbler_tray_{i}","0211_095657292: front plate from -457 to -601 mm; the upper corner is at -458 in a two-photo fit with 0810_072340927. It was drawn 499 to 679 mm below the origin.",size=sz,pos=[x,y,z],pos_err_mm=25,source="0211_095657292, 0708_165105139")
s("room_bubbler_tray_load","Moves with the tray.",pos=[590,-540,-2235])
s("room_tray2_cables","The wall is visible between the rungs of the middle level in 0211_095657292 and 0810_072331838: only a few cables lie there.",density=0.5,note="Middle level: a few single cables only. 7 kg, uncertain by a factor 2.")
for l in (1,2,3):
    y={1:1022,2:1225,3:1385}[l]
    s(f"room_tray{l}_bracket_w1","Bracket seen in 0211_095657292 (lowest level).",pos=[-2300,y,-2160],pos_err_mm=80)
    s(f"room_tray{l}_bracket_w2","Bracket seen in 0211_095657292 (lowest level).",pos=[-1200,y,-2160],pos_err_mm=80)
s("photo_col_ne_base","Four corners measured in 0515_081914503.",size=[482,20,490],pos=[906,-1500,665],confidence="photo",size_err_mm=30,pos_err_mm=50,source="0515_081914503")
s("pf_chamber_port_s","0515_071212505, 0515_071218591 and 0213_173659990 show a south port as large as the north port.",r_in=86,r_out=90)
# slot
c=np.array([25,20]);z0,z1=-35,175
a0=np.arcsin((z0-20)/600);a1=np.arcsin((z1-20)/600)
o=[[round(25+600*np.cos(t),1),round(20+600*np.sin(t),1)] for t in np.linspace(a0,a1-2*np.pi,60)]   # the long way round
b0=np.arcsin(z0/100); b1=th(60)
h=[[round(100*np.cos(t),1),round(100*np.sin(t),1)] for t in np.linspace(b1,b0+2*np.pi,40)]
s("pile_lipe_disc_up","0515_081914503 shows the slot uncovered: 210 mm wide, not 70 mm.",poly=o+[[125,175]]+h,source="0804_070906233, 0810_073846167, 0804_070921122, 0515_081914503; Athens 2026 p. 11, Sept 2026 FLUKA; Weiss 2015",note="Radius 600 and top (65 mm above the floor) are measured in the photos. The bottom is NOT seen: 22 cm against 10-11 cm in the sources, see research. The slot for the pumping line is 210 +- 30 mm wide between z = -35 and 175 (0515_081914503, before the pile was built); its depth is not seen, half of the disc (110 mm) is assumed. A valve lies in it.")
A.append(dict(id="rc_floor_valve",name="Vacuum valve with drive in the slot of the Li-PE disc",group="beamline",shape="box",size=[200,95,85],pos=[340,-1500,2],material="Al",density=3.1,confidence="guess",size_err_mm=50,pos_err_mm=60,source="0515_081914503, 0515_071218591",color="#8b8f94",note="Valve with OPEN/CLOSED indicator, seen in May. In July the green slabs cover this place. Height and mass (5 kg) are assumed."))
json.dump(dict(drop=list(drop),set=S,add=A,why={**W,**drop,**{x['id']:x['note'] for x in A}}),open('changes_roomcheck.json','w'),indent=1)
