import pandas as pd
p=pd.read_csv('../../holistic2/geant/field/b12_out_geant2.csv'); p['cls']=p.volume.str.split(':').str[0]; p['volume']=p.volume.str.split(':').str[-1]; print(p.groupby('cls').size())
for c,q in p.groupby('cls'):
    if c in('plastic','wall','liquid','lsvessel','chamber','wrap'): q.drop(columns='cls').sample(min(len(q),150000),random_state=1).to_csv(f'/tmp/second_g4/src/data/geometry/wl_{c}.csv',index=False)
