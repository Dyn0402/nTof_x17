"""mkvar.py -- room tables with metal added: S1 = upper limits of what the photos allow, S3 = 130 kg of steel in four posts (hard's candidate). -> model/{S1,S3}_{none,B4C,3He}.txt, variants.csv"""
import re,pandas as pd
M='/media/ucla/work/ntof_pass2/holistic3/room/model/'; I='1 0 0 0 1 0 0 0 1'; RZ='1 0 0 0 2.22045e-16 1 0 -1 2.22045e-16'; R=[]
def box(i,tag,kg,h,c,rho=7.85): return '|'.join([i,tag,'steel',f'{rho:.6g}',f'{kg:.6g}','0','box',' '.join(map(str,h)),I,' '.join(map(str,c))])
for per,f in dict(none='room_0709_np.txt',B4C='r3_b4n.txt',**{'3He':'room_0801_np.txt'}).items():
    L=open(M+f).read().split('\n'); L=[l for l in L if l]; o=[]
    for l in L:
        c=l.split('|'); i=c[0]; old=float(c[4]); why=None
        if c[2]=='Al' and re.match(r'pf_(chamber|joint_top|window_flange|window_neck)|photo_pipe_up',i): c[2]='SS'; k=8.0/2.7; c[3]=f'{float(c[3])*k:.6g}'; why='vacuum parts: stainless steel instead of aluminium'
        elif c[2]=='Al' and re.match(r'photo_col_.*_(plate|base)$',i): c[2]='steel'; k=7.85/2.7; c[3]=f'{float(c[3])*k:.6g}'; why='column plates and bases: steel instead of aluminium (against the look)'
        elif i=='photo_yellow_cylinder': k=7.85/float(c[3]); c[2]='steel'; c[3]='7.85'; why='cylinder under the mats: solid steel instead of polyethylene'
        elif c[1] in('electronics','cables'): k=2.; c[3]=f'{float(c[3])*2:.6g}'; why=c[1]+' x 2'
        elif c[2] in('Fe','SS','steel') and re.match(r'(cab_|photo_stand|photo_lift|room_lift|vr_lift|vr_patch|photo_hoist)',i): k=2.; c[3]=f'{float(c[3])*2:.6g}'; why='rack, stand, lift gear x 2'
        if why: c[4]=f'{old*k:.6g}'; R.append(dict(per=per,id=re.sub('#.*','',i),mat=c[2],kg_before=old,kg_after=old*k,why=why))
        o.append('|'.join(c))
    X=[]
    # screws, T-nuts and angle joints of the profiles: 8 kg; mu-metal and PMT bases: 6 kg (assumed upper limits)
    for a,(x,z) in enumerate([(375,375),(375,-375),(-375,375),(-375,-375)]):
        for b,y in enumerate((-420,280)): X.append(box(f'xfe1_screw{a}{b}','metal1',1.0,(7,45.5,50),(x,y,z)))
    for a,(x,z) in enumerate([(-16,470),(16,-470),(470,16),(-470,-16)]): X.append(box(f'xfe1_pmt{a}','metal1',1.5,(20,119.4,20) if False else (20,40,59.7) if abs(x)>100 else (59.7,40,20),(x,480,z)))
    R+= [dict(per=per,id='xfe1_screw',mat='steel',kg_before=0,kg_after=8.,why='screws, nuts (assumed)'),dict(per=per,id='xfe1_pmt',mat='steel',kg_before=0,kg_after=6.,why='PMT shields, connectors (assumed)')]
    open(f'model/S1_{per}.txt','w').write('\n'.join(o+X)+'\n')
    P=[box(f'xfe3_post{a}','metal3',32.5,(29.38,600,29.38),(x,-35,z)) for a,(x,z) in enumerate([(400,400),(400,-400),(-400,400),(-400,-400)])]
    open(f'model/S3_{per}.txt','w').write('\n'.join(L+P)+'\n')
R=pd.DataFrame(R); g=R.groupby(['per','why'],sort=False)[['kg_before','kg_after']].sum(); g['added']=g.kg_after-g.kg_before; print(g.round(1).to_string()); R.to_csv('variants.csv',index=False)
