"""fam.py -- cable volumes of the room model grouped by type: mass inside 1 / 1.5 m, copper and hydrogen captures per pulse (condor room runs of round 3, 1-20 ms), hard pulses from cable copper. -> fam.csv, vol.csv"""
import sys,re,json; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); import numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic3/'; M='/media/ucla/work/ntof_pass2/holistic4/metal/'
def fam(n):
    for f,r in (('ribbon',r'cab_rib|vs_cab_rib'),('sipm wire',r'vs_cab_sipm'),('red HV near',r'vs_cab_hv|cab_hv'),('red HV far',r'cab_(fall|colw)_red|cab_hv_run'),('gas tube',r'vs_gas'),('earth',r'cab_earth|arm_braid'),('mains',r'cab_mains'),('network',r'cab_(fall|colw)_blue|rack_coil'),('house coax',r'cab_fall_brown|cab_colw_brown'),('trays, basket',r'room_tray|room_basket'),('sensor',r'h3_sensor')):
        if re.match(r'('+r+')',n): return f
    return 'sig:'+re.sub(r'_\d+(_early)?$','',n)
if __name__=='__main__':
    R=[]
    for per,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
        C=json.load(open(H+f'ref3/room2/cap_{s}.json')); I=pd.read_csv(M+f'inv_{per}.csv'); I=I[(I.mat=='cable')|I.tag.eq('cables')]; I['root']=I.id.str.replace('#.*$','',regex=True)
        G=I.groupby('root').agg(kg=('kg','sum'),mat=('mat','first'),d=('d_mean','mean'),dmin=('d_min','min'),kg1=('s0','sum')).reset_index(); near=I.assign(k1=I[['s0','s1','s2','s3']].sum(axis=1),k15=I[['s0','s1','s2','s3','s4']].sum(axis=1)).groupby('root')[['k1','k15']].sum(); G=G.drop(columns='kg1').merge(near,left_on='root',right_index=True)
        cap={}
        for k,v in C.items():
            q=k.split('|'); cap[(q[2],int(q[1]))]=cap.get((q[2],int(q[1])),0)+v
        if per=='none': print(list(C.items())[:4])
        G['Cu']=[cap.get((n,29),0) for n in G.root]; G['H']=[cap.get((n,1),0) for n in G.root]; G['per']=per; G['fam']=G.root.map(fam); R.append(G)
    R=pd.concat(R); R.to_csv('vol.csv',index=False); T=R.groupby(['fam','per'],sort=False).agg(n=('kg','size'),kg=('kg','sum'),k1=('k1','sum'),k15=('k15','sum'),d=('d','mean'),dmin=('dmin','min'),Cu=('Cu','sum'),H=('H','sum')).reset_index(); T.to_csv('fam.csv',index=False); pd.set_option('display.width',200); print(T.round(3).to_string())
    print(R.groupby('per')[['kg','k1','k15','Cu','H']].sum())
